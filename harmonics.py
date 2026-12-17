#!/usr/bin/env python3
"""Harmonic tone of the standing plate.

The plate is the same instrument as app.py. This one also sounds.
The three loudest spheres are the notes. A sphere's pitch is its own
two primes, folded into one octave of the pitch knob. That pitch rings
again an octave higher, on the same clock. The pulse is an octave of
one shared bar, taken from how high the larger prime sits. The ghost
brings in the larger prime's own harmonic when that pitch is different.
The two orders of a pair are the coin of one walker. When they agree
the note swells, and when they oppose it ducks. The carrier follows
the walker's phase, and the octave follows twice that phase. The tone
is 16-bit stereo on the NVIDIA HDMI device the monitor is plugged into.

    python harmonics.py
    python harmonics.py --selftest

The picture-only plate stays on app.py.

Drag a knob. The wheel on pitch moves by a semitone. Click the plate
to strike it. Space pauses the picture and the tone holds. M mutes.
N snaps. S saves. R reseeds. Esc quits. The demo button walks every
dial slowly, and the speeds trade places so the combinations keep
changing.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import re
import sys
import threading
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import app

SR = 48000
CHUNK = 2048
STRIP = 108
# Settled plate peaks near 0.15 at level 0.65. The monitor speakers need
# the output stage louder than that. The hear check measures the render
# before this gain.
SPEAK = 4.5
AUDIO = (
    ("pitch", 220.0, 55.0, 880.0),
    ("level", 0.65, 0.0, 1.0),
)
# One shared bar. Every pulse is an octave of this bar, so the notes
# stay on one grid. The pitch knob only sets the reference the primes
# fold into.
BAR_HZ = 1.25
VOICES = 3
HOLD = 0.28
EDGE = 0.45
NOTE = 0.62
# The octave is the same pitch, doubled. Strong enough to ring with it.
OCTAVE = 0.55
# Coin overlap. One face leaves the note alone. Agreement swells it,
# opposition ducks it, and the average over a spin stays put.
WALK = 0.55
PHASE_TAU = 0.06


def _fold(ratio: float) -> float:
    folded = float(ratio)
    while folded >= 2.0:
        folded *= 0.5
    while folded < 1.0:
        folded *= 2.0
    return folded


def _octave_pulses(prime: int) -> int:
    """Largest power of two that does not pass the prime."""
    step = 1
    while step * 2 <= int(prime):
        step *= 2
    return step


def audio_centers():
    return [(86, app.FIELD + 56), (198, app.FIELD + 56)]


def _mono(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples)
    if audio.ndim == 2:
        return audio.mean(axis=1)
    return audio


def _spectrum_rgb(index: int, count: int) -> tuple[int, int, int]:
    t = index / max(1, count - 1)
    stops = ((226, 184, 96), (86, 196, 176), (186, 140, 230))
    if t < 0.5:
        blend = t / 0.5
        a, b = stops[0], stops[1]
    else:
        blend = (t - 0.5) / 0.5
        a, b = stops[1], stops[2]
    return tuple(int((1.0 - blend) * a[c] + blend * b[c]) for c in range(3))


class Tone:
    """Each prime pair folded into the octave, locked to one bar.

    The swapped orders are the two faces of the coin. Their relative
    phase is the interference, and the bundle's phase is the walker.
    """

    def __init__(self, n: int):
        self.n = n
        modes = np.array(app.MODES[:n], dtype=np.float64)
        nx = modes[:, 0]
        ny = modes[:, 1]
        order: list[int] = []
        index: dict[int, int] = {}
        group = np.zeros(n, np.int64)
        for i, total in enumerate((nx + ny).astype(np.int64)):
            key = int(total)
            if key not in index:
                index[key] = len(order)
                order.append(key)
            group[i] = index[key]
        self.mode_group = group
        self.n_groups = len(order)
        hi_prime = np.zeros(self.n_groups, np.float64)
        lo_prime = np.zeros(self.n_groups, np.float64)
        for i in range(n):
            g = int(group[i])
            pair = (float(nx[i]), float(ny[i]))
            hi_prime[g] = max(hi_prime[g], max(pair))
            lo_prime[g] = min(pair) if lo_prime[g] == 0.0 else min(lo_prime[g], min(pair))
        self.center_ratio = np.array([_fold(hi_prime[g] / lo_prime[g]) for g in range(self.n_groups)])
        self.edge_ratio = np.array([_fold(hi_prime[g]) for g in range(self.n_groups)])
        self.division = np.array([_octave_pulses(int(hi_prime[g])) for g in range(self.n_groups)], np.float64)
        side = np.clip((nx - ny) / 9.0, -1.0, 1.0)
        self.left = np.cos((side + 1.0) * math.pi / 4.0)
        self.right = np.sin((side + 1.0) * math.pi / 4.0)
        self.phase = np.zeros(self.n_groups, np.float64)
        self.edge_phase = np.zeros(self.n_groups, np.float64)
        self.octave_phase = np.zeros(self.n_groups, np.float64)
        self.gain = np.zeros(self.n_groups, np.float64)
        self.edge_gain = np.zeros(self.n_groups, np.float64)
        self.pan_l = np.full(self.n_groups, 0.7071)
        self.pan_r = np.full(self.n_groups, 0.7071)
        self.coin = np.sign(nx - ny).astype(np.int64)
        self.face_l = np.full((self.n_groups, 2), 0.7071)
        self.face_r = np.full((self.n_groups, 2), 0.7071)
        for i in range(n):
            slot = 0 if self.coin[i] >= 0 else 1
            self.face_l[int(group[i]), slot] = self.left[i]
            self.face_r[int(group[i]), slot] = self.right[i]
        self.walk = np.zeros(self.n_groups, np.float64)
        self.edge_walk = np.zeros(self.n_groups, np.float64)
        self.bar = 0.0

    def center_hz(self, f0: float, mode: int) -> float:
        return float(max(1.0, f0)) * float(self.center_ratio[int(self.mode_group[mode])])

    def edge_hz(self, f0: float, mode: int) -> float:
        return float(max(1.0, f0)) * float(self.edge_ratio[int(self.mode_group[mode])])

    def pulse_rate(self, mode: int) -> float:
        return BAR_HZ * float(self.division[int(self.mode_group[mode])])

    def _targets(self, zabs: np.ndarray, qabs: np.ndarray, ghost: float):
        best_z = np.zeros(self.n_groups, np.float64)
        best_q = np.zeros(self.n_groups, np.float64)
        winner = np.full(self.n_groups, -1, np.int64)
        for i in range(self.n):
            g = int(self.mode_group[i])
            if zabs[i] >= best_z[g]:
                best_z[g] = zabs[i]
                winner[g] = i
            if qabs[i] > best_q[g]:
                best_q[g] = qabs[i]
        target = np.zeros(self.n_groups, np.float64)
        edge = np.zeros(self.n_groups, np.float64)
        pan_l = self.pan_l.copy()
        pan_r = self.pan_r.copy()
        if float(best_z.max()) >= 0.02:
            floor = HOLD * float(best_z.max())
            chosen = [int(g) for g in np.argsort(best_z)[::-1] if best_z[g] >= floor][:VOICES]
            for g in chosen:
                target[g] = best_z[g]
                edge[g] = best_q[g] * float(ghost) * EDGE
                lead = int(winner[g])
                if lead >= 0:
                    pan_l[g] = self.left[lead]
                    pan_r[g] = self.right[lead]
        return target, edge, pan_l, pan_r

    def voiced_modes(self, z) -> np.ndarray:
        zabs = np.abs(np.asarray(z)).astype(np.float64)
        target, _edge, _left, _right = self._targets(zabs, np.zeros(self.n, np.float64), 0.0)
        heard = np.zeros(self.n, dtype=bool)
        for i, g in enumerate(self.mode_group):
            lead = float(target[int(g)])
            heard[i] = lead > 0.0 and zabs[i] >= 0.45 * lead
        return heard

    def _coin(self, amp: np.ndarray):
        """Bundle the two directions of each pair. Tilt is their overlap."""
        pos = np.zeros(self.n_groups, np.complex128)
        neg = np.zeros(self.n_groups, np.complex128)
        amp = np.asarray(amp, dtype=np.complex128)
        for i in range(self.n):
            g = int(self.mode_group[i])
            if self.coin[i] >= 0:
                pos[g] += amp[i]
            else:
                neg[g] += amp[i]
        incoh = np.abs(pos) ** 2 + np.abs(neg) ** 2
        tilt = np.zeros(self.n_groups, np.float64)
        hot = incoh > 1e-10
        tilt[hot] = np.clip((2.0 * np.real(pos[hot] * np.conj(neg[hot]))) / incoh[hot], -1.0, 1.0)
        den = incoh + 1e-12
        pl = (np.abs(pos) ** 2 * self.face_l[:, 0] + np.abs(neg) ** 2 * self.face_l[:, 1]) / den
        pr = (np.abs(pos) ** 2 * self.face_r[:, 0] + np.abs(neg) ** 2 * self.face_r[:, 1]) / den
        norm = np.hypot(pl, pr)
        good = hot & (norm > 1e-8)
        pl = np.where(good, pl / np.maximum(norm, 1e-12), self.pan_l)
        pr = np.where(good, pr / np.maximum(norm, 1e-12), self.pan_r)
        return pos + neg, tilt, pl, pr, incoh

    def _approach(self, current: np.ndarray, bundle: np.ndarray, incoh: np.ndarray, idx: np.ndarray):
        """Settle the oscillator onto the walker's phase inside this buffer."""
        alive = np.abs(bundle) > np.maximum(1e-4, 0.25 * np.sqrt(incoh))
        want = np.where(alive, np.angle(bundle), current)
        delta = np.angle(np.exp(1j * (want - current))) * alive
        fade = 1.0 - np.exp(-idx / (SR * PHASE_TAU))
        offset = current[:, None] + delta[:, None] * fade[None, :]
        done = 1.0 - math.exp(-float(idx.shape[0]) / (SR * PHASE_TAU))
        nxt = np.mod(current + delta * done, 2.0 * math.pi)
        return offset, nxt

    def render(self, n_samples: int, z, q, f0: float, level: float, ghost: float) -> np.ndarray:
        z_c = np.asarray(z, dtype=np.complex128)
        q_c = np.asarray(q, dtype=np.complex128)
        zabs = np.abs(z_c)
        qabs = np.abs(q_c)
        target, edge, pan_l, pan_r = self._targets(zabs, qabs, ghost)
        bundle, tilt, pan_l, pan_r, incoh = self._coin(z_c)
        q_bundle, q_tilt, _ql, _qr, q_incoh = self._coin(q_c)
        target = target * (1.0 + WALK * tilt)
        edge = edge * (1.0 + WALK * q_tilt)
        self.pan_l = pan_l
        self.pan_r = pan_r
        idx = np.arange(n_samples, dtype=np.float64)
        offset, self.walk = self._approach(self.walk, bundle, incoh, idx)
        edge_offset, self.edge_walk = self._approach(self.edge_walk, q_bundle, q_incoh, idx)
        mix = 1.0 - math.exp(-n_samples / (SR * 0.07))
        gain = self.gain + (target - self.gain) * mix
        edge_gain = self.edge_gain + (edge - self.edge_gain) * mix
        ramp = idx / max(n_samples - 1, 1)
        grown = self.gain[:, None] + (gain - self.gain)[:, None] * ramp
        opened = self.edge_gain[:, None] + (edge_gain - self.edge_gain)[:, None] * ramp
        self.gain = gain
        self.edge_gain = edge_gain
        bar_step = 2.0 * math.pi * BAR_HZ / SR
        bar = np.mod(self.bar + bar_step * idx, 2.0 * math.pi) / (2.0 * math.pi)
        cycle = np.mod(bar[None, :] * self.division[:, None], 1.0)
        hump = np.sin(np.pi * np.clip(cycle / NOTE, 0.0, 1.0)) ** 2
        env = np.where(cycle < NOTE, hump, 0.0)
        f0 = float(max(1.0, f0))
        step = 2.0 * math.pi * f0 / SR
        center_step = step * self.center_ratio
        edge_step = step * self.edge_ratio
        carrier = self.phase[:, None] + offset + center_step[:, None] * idx
        overtone = self.octave_phase[:, None] + 2.0 * offset + (2.0 * center_step)[:, None] * idx
        edge_car = self.edge_phase[:, None] + edge_offset + edge_step[:, None] * idx
        voice = env * (grown * (np.sin(carrier) + OCTAVE * np.sin(overtone)) + opened * np.sin(edge_car))
        scale = float(level) * 0.85
        left = (voice * pan_l[:, None]).sum(axis=0) * scale
        right = (voice * pan_r[:, None]).sum(axis=0) * scale
        self.phase = np.mod(self.phase + center_step * n_samples, 2.0 * math.pi)
        self.octave_phase = np.mod(self.octave_phase + 2.0 * center_step * n_samples, 2.0 * math.pi)
        self.edge_phase = np.mod(self.edge_phase + edge_step * n_samples, 2.0 * math.pi)
        self.bar = float(np.mod(self.bar + bar_step * n_samples, 2.0 * math.pi))
        audio = np.tanh(np.stack((left, right), axis=1))
        return audio.astype(np.float32)


def tone_pcm(samples: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(samples) * 32767.0, -32767, 32767).astype(np.int16)


def speak_pcm(samples: np.ndarray) -> np.ndarray:
    shaped = np.tanh(np.asarray(samples, dtype=np.float64) * SPEAK)
    return tone_pcm(shaped)


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = np.ascontiguousarray(tone_pcm(samples))
    channels = 1 if pcm.ndim == 1 else int(pcm.shape[1])
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())


def _note_name(hz: float) -> str:
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    midi = int(round(12.0 * math.log2(hz / 440.0))) + 69
    midi = min(127, max(0, midi))
    return f"{names[midi % 12]}{midi // 12 - 1}"


def knobs_from_defaults() -> dict:
    knobs = app.knobs_from_defaults()
    for name, cur, _lo, _hi in AUDIO:
        knobs[name] = cur
    return knobs


# Every dial drifts on its own slow period. The periods trade places
# so each pairing of speeds comes around. Level stays up in its travel
# so the piece does not mute itself.
SWAP_SEC = 36.0
SLOW_SEC = 46.0
SLOWER_SEC = 210.0


def _dial_bounds() -> list[tuple[str, float, float]]:
    rows = [(name, float(lo), float(hi)) for name, _cur, lo, hi, _group in app.KNOBS]
    for name, _cur, lo, hi in AUDIO:
        if name == "level":
            lo = max(float(lo), 0.28)
        rows.append((name, float(lo), float(hi)))
    return rows


def demo_rect() -> tuple[int, int, int, int]:
    return (app.FIELD + 16, app.FIELD - 30, 108, 22)


def demo_at(mx: int, my: int) -> bool:
    x, y, w, h = demo_rect()
    return x <= mx < x + w and y <= my < y + h


class DialDemo:
    """Slow motion for every dial. Speeds are a fixed set that the dials swap."""

    def __init__(self):
        self.bounds = _dial_bounds()
        self.names = [name for name, _lo, _hi in self.bounds]
        count = len(self.names)
        span = np.geomspace(SLOW_SEC, SLOWER_SEC, count)
        self.period = span.astype(np.float64).copy()
        self.phase = np.zeros(count, np.float64)
        self.age = 0.0
        self.on = False
        self._pair = 0
        self._pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]

    def capture(self, knobs: dict) -> None:
        for i, name in enumerate(self.names):
            self.phase[i] = self._phase_for(i, float(knobs[name]))

    def retune(self, name: str, knobs: dict) -> None:
        index = self.names.index(name)
        self.phase[index] = self._phase_for(index, float(knobs[name]))

    def _phase_for(self, index: int, value: float) -> float:
        _name, lo, hi = self.bounds[index]
        pos = 0.0 if hi <= lo else (value - lo) / (hi - lo)
        pos = min(1.0, max(0.0, pos))
        return math.asin(min(1.0, max(-1.0, 2.0 * pos - 1.0)))

    def _swap(self) -> None:
        left, right = self._pairs[self._pair % len(self._pairs)]
        self._pair += 1
        self.period[left], self.period[right] = self.period[right], self.period[left]

    def advance(self, dt: float, knobs: dict, held: set[str]) -> None:
        if not self.on or dt < 0.0:
            return
        self.age += dt
        while self.age >= SWAP_SEC:
            self.age -= SWAP_SEC
            self._swap()
        for i, name in enumerate(self.names):
            if name in held:
                self.phase[i] = self._phase_for(i, float(knobs[name]))
                continue
            self.phase[i] += 2.0 * math.pi * dt / float(self.period[i])
            pos = 0.5 + 0.5 * math.sin(float(self.phase[i]))
            _name, lo, hi = self.bounds[i]
            knobs[name] = lo + (hi - lo) * pos


def demo_check() -> None:
    """The dials drift slowly, and a swap trades two speeds without a jump."""
    demo = DialDemo()
    if len(demo.names) < 8:
        raise SystemExit(f"FAIL demo is missing dials, {len(demo.names)}")
    if len(set(np.round(demo.period, 6))) != len(demo.period):
        raise SystemExit("FAIL demo speeds are not all different")
    if float(demo.period.min()) < SLOW_SEC - 1e-6 or float(demo.period.max()) > SLOWER_SEC + 1e-6:
        raise SystemExit(f"FAIL demo speeds left the slow range, {demo.period.min():.1f}..{demo.period.max():.1f}")
    knobs = knobs_from_defaults()
    demo.on = True
    demo.capture(knobs)
    before = {name: float(knobs[name]) for name in demo.names}
    demo.advance(0.05, knobs, set())
    for name, _lo, hi in demo.bounds:
        span = hi - _lo
        if abs(knobs[name] - before[name]) > 0.01 * max(span, 1e-6):
            raise SystemExit(f"FAIL {name} jumped at the start of the demo")
    periods = demo.period.copy()
    demo._swap()
    changed = [demo.names[i] for i in range(len(demo.names)) if demo.period[i] != periods[i]]
    if len(changed) != 2 or not np.array_equal(np.sort(demo.period), np.sort(periods)):
        raise SystemExit(f"FAIL a swap did not trade two speeds, {changed}")
    demo.capture(knobs)
    frozen = {name: float(knobs[name]) for name in demo.names}
    demo._swap()
    demo.advance(0.0, knobs, set())
    for name in demo.names:
        if knobs[name] != frozen[name]:
            raise SystemExit(f"FAIL {name} jumped when speeds swapped")
    print(
        f"DEMO_OK  dials {len(demo.names)}  speeds {demo.period.min():.0f}..{demo.period.max():.0f}s  "
        f"swap {SWAP_SEC:.0f}s  pairs {len(demo._pairs)}",
        flush=True,
    )


def audio_at(mx: int, my: int) -> int:
    if my < app.FIELD:
        return -1
    for i, (cx, cy) in enumerate(audio_centers()):
        if (mx - cx) ** 2 + (my - cy) ** 2 <= 26 ** 2:
            return i
        if cx - 40 <= mx <= cx + 40 and cy + app.RADIUS + 2 <= my <= cy + app.RADIUS + 18:
            return i
    return -1


def _audio_pos(index: int, value: float) -> float:
    _name, _cur, lo, hi = AUDIO[index]
    if hi <= lo:
        return 0.0
    return min(1.0, max(0.0, (value - lo) / (hi - lo)))


def _audio_value(index: int, pos: float) -> float:
    _name, _cur, lo, hi = AUDIO[index]
    return lo + (hi - lo) * min(1.0, max(0.0, pos))


def partial_energy(samples: np.ndarray, freq: float, width: float = 4.0) -> float:
    mono = _mono(samples).astype(np.float64)
    window = np.hanning(mono.shape[0]).astype(np.float64)
    spec = np.abs(np.fft.rfft(mono * window))
    freqs = np.fft.rfftfreq(mono.shape[0], 1.0 / SR)
    band = (freqs >= freq - width) & (freqs <= freq + width)
    return float(spec[band].sum())


def pulse_hz(samples: np.ndarray, carrier: float) -> float:
    """Repetition rate of the amplitude around one partial."""
    mono = _mono(samples).astype(np.float64)
    time = np.arange(mono.shape[0], dtype=np.float64) / SR
    cosine = mono * np.cos(2.0 * math.pi * carrier * time)
    sine = mono * np.sin(2.0 * math.pi * carrier * time)
    width = max(1, int(SR * 0.036))
    window = np.ones(width, dtype=np.float64) / width
    env = np.sqrt(np.convolve(cosine, window, mode="same") ** 2 + np.convolve(sine, window, mode="same") ** 2)
    env = env - float(env.mean())
    env[:width] = 0.0
    env[-width:] = 0.0
    corr = np.fft.irfft(np.abs(np.fft.rfft(env)) ** 2)
    lo = int(SR / 12.0)
    hi = min(int(SR / 0.4), corr.shape[0] - 1)
    span = corr[lo:hi]
    peaks = np.flatnonzero((span[1:-1] > span[:-2]) & (span[1:-1] >= span[2:])) + 1
    if peaks.size == 0:
        lag = lo + int(np.argmax(span))
    else:
        lag = lo + int(peaks[int(np.argmax(span[peaks]))])
    return float(SR / lag)


def draw_demo(surface, small, on: bool, hot: bool) -> None:
    import pygame

    x, y, w, h = demo_rect()
    rect = pygame.Rect(x, y, w, h)
    if on:
        fill = (210, 168, 96) if hot else (176, 132, 64)
        ink = (28, 22, 14)
        label = "demo on"
    else:
        fill = (48, 54, 62) if hot else (28, 32, 38)
        ink = (214, 184, 110)
        label = "demo"
    pygame.draw.rect(surface, fill, rect, border_radius=8)
    pygame.draw.rect(surface, (214, 184, 110), rect, width=1, border_radius=8)
    img = small.render(label, True, ink)
    surface.blit(img, (x + (w - img.get_width()) // 2, y + (h - img.get_height()) // 2))


def draw_strip(surface, small, knobs, field, hot: int, muted: bool, sink: str, tone: Tone):
    import pygame

    width = app.FIELD + app.PANEL_W
    surface.fill((10, 12, 16), pygame.Rect(0, app.FIELD, width, STRIP))
    pygame.draw.line(surface, (54, 60, 68), (0, app.FIELD), (width, app.FIELD))
    for i, (name, _cur, _lo, _hi) in enumerate(AUDIO):
        cx, cy = audio_centers()[i]
        pos = _audio_pos(i, knobs[name])
        accent = (226, 184, 96) if i == 0 else (220, 214, 200)
        if muted and i == 1:
            accent = (120, 80, 70)
        if i == hot:
            accent = tuple(min(255, c + 40) for c in accent)
        pygame.draw.circle(surface, (24, 28, 32), (cx, cy), app.RADIUS)
        track = app._arc_points(cx, cy, app.RADIUS - 1, 1.0, 28)
        if len(track) > 1:
            pygame.draw.lines(surface, (58, 64, 70), False, track, 2)
        filled = app._arc_points(cx, cy, app.RADIUS - 1, pos, max(2, int(28 * pos)))
        if len(filled) > 1:
            pygame.draw.lines(surface, accent, False, filled, 2)
        a, b = app._tick(cx, cy, pos)
        pygame.draw.line(surface, accent, a, b, 2)
        if muted and i == 1:
            shown = "mute"
        elif i == 0:
            shown = _note_name(knobs[name])
        else:
            shown = f"{knobs[name]:.2f}"
        val = small.render(shown, True, accent)
        label = small.render(name, True, (214, 216, 208))
        surface.blit(val, (cx - val.get_width() // 2, cy - val.get_height() // 2))
        surface.blit(label, (cx - label.get_width() // 2, cy + app.RADIUS + 3))
    zabs = np.abs(field.z)
    qabs = np.abs(field.q)
    voiced = tone.voiced_modes(field.z) if tone is not None else np.ones(field.n, dtype=bool)
    top = max(float(zabs.max()), float(qabs.max()), 1e-6)
    surface.blit(small.render("spectrum", True, (214, 216, 208)), (292, app.FIELD + 8))
    surface.blit(small.render("ghost", True, (214, 140, 48)), (392, app.FIELD + 8))
    base = app.FIELD + STRIP - 22
    for i in range(field.n):
        x = 292 + i * 39
        hs = int(48 * float(zabs[i]) / top)
        hg = int(48 * float(qabs[i]) / top)
        ink = _spectrum_rgb(i, field.n)
        ghost_ink = (214, 140, 48)
        if not bool(voiced[i]):
            ink = tuple(int(c * 0.28) for c in ink)
            ghost_ink = tuple(int(c * 0.28) for c in ghost_ink)
        if hs > 0:
            pygame.draw.rect(surface, ink, pygame.Rect(x, base - hs, 14, hs))
        if hg > 0:
            pygame.draw.rect(surface, ghost_ink, pygame.Rect(x + 16, base - hg, 8, hg))
    low = small.render("low", True, _spectrum_rgb(0, field.n))
    high = small.render("high", True, _spectrum_rgb(field.n - 1, field.n))
    surface.blit(low, (292, base + 2))
    surface.blit(high, (292 + (field.n - 1) * 39 - high.get_width() + 14, base + 2))
    hz = small.render(f"{knobs['pitch']:.0f} Hz    m mute", True, (150, 156, 146))
    surface.blit(hz, (24, app.FIELD + 8))
    ink = (180, 90, 70) if sink.startswith("audio off") else (214, 184, 110)
    tag = small.render(sink, True, ink)
    surface.blit(tag, (width - tag.get_width() - 16, app.FIELD + 8))


def _pulse_depth(samples: np.ndarray) -> tuple[float, float]:
    """Quiet and loud levels of the mix, so a held chord fails this."""
    mono = np.abs(_mono(samples).astype(np.float64))
    width = max(1, int(SR * 0.018))
    smooth = np.convolve(mono, np.ones(width) / width, mode="same")
    body = smooth[width:-width]
    return float(np.quantile(body, 0.10)), float(np.quantile(body, 0.90))


def _carrier_peaks(samples: np.ndarray) -> int:
    """Loud pitches, with neighbors inside 20 Hz counted as one note."""
    mono = _mono(samples).astype(np.float64)
    spec = np.abs(np.fft.rfft(mono * np.hanning(mono.shape[0])))
    bins = np.fft.rfftfreq(mono.shape[0], 1.0 / SR)
    keep = (bins >= 160.0) & (bins <= 1400.0)
    mag = spec[keep]
    freqs = bins[keep]
    if mag.size == 0 or float(mag.max()) <= 0.0:
        return 0
    found: list[float] = []
    for j in np.argsort(mag)[::-1]:
        if mag[j] < 0.25 * mag.max():
            break
        freq = float(freqs[j])
        if all(abs(freq - kept) > 20.0 for kept in found):
            found.append(freq)
    return len(found)


def _cents(hz: float, target: float) -> float:
    return abs(1200.0 * math.log2(hz / target))


def _bin_angle(samples: np.ndarray, freq: float) -> float:
    mono = _mono(samples).astype(np.float64)
    spec = np.fft.rfft(mono * np.hanning(mono.shape[0]))
    freqs = np.fft.rfftfreq(mono.shape[0], 1.0 / SR)
    k = int(np.argmin(np.abs(freqs - freq)))
    return float(np.angle(spec[k]))


def _phase_delta(a: np.ndarray, b: np.ndarray, freq: float) -> float:
    return float(np.angle(np.exp(1j * (_bin_angle(b, freq) - _bin_angle(a, freq)))))


def hear_check() -> None:
    """Pitches come from the primes. Each rings its octave on the shared bar."""
    f0 = 220.0
    low, higher = 0, 8
    tone = Tone(16)
    z = np.zeros(16, np.complex64)
    q = np.zeros(16, np.complex64)
    z[low] = 1.0
    z[higher] = 1.0
    mixed = tone.render(SR * 4, z, q, f0, 0.7, 0.0)
    got_low = pulse_hz(mixed, tone.center_hz(f0, low))
    got_high = pulse_hz(mixed, tone.center_hz(f0, higher))
    want_low = tone.pulse_rate(low)
    want_high = tone.pulse_rate(higher)
    pair = tone.center_hz(f0, low)
    upper = tone.center_hz(f0, higher)
    octave = pair * 2.0
    rms = float(np.sqrt(np.mean(_mono(mixed).astype(np.float64) ** 2)))
    dip_quiet, dip_loud = _pulse_depth(mixed)
    duo = _carrier_peaks(mixed)
    if rms < 0.02:
        raise SystemExit(f"FAIL pulsed tone is silent, rms {rms:.4f}")
    if abs(got_low - want_low) / want_low > 0.12 or abs(got_high - want_high) / want_high > 0.12:
        raise SystemExit(
            f"FAIL pulse missed the bar, low {got_low:.2f} vs {want_low:.2f}, high {got_high:.2f} vs {want_high:.2f}"
        )
    if abs((got_high / got_low) - 2.0) / 2.0 > 0.12:
        raise SystemExit(f"FAIL pulses are not an octave apart, {got_high:.2f} vs {got_low:.2f}")
    if dip_loud < 0.02 or dip_quiet > dip_loud * 0.45:
        raise SystemExit(f"FAIL rhythm washed out, quiet {dip_quiet:.3f} loud {dip_loud:.3f}")
    if duo < 2 or duo > 6:
        raise SystemExit(f"FAIL two spheres came out as {duo} pitches")
    if _cents(pair, f0 * 3.0 / 2.0) > 8.0 or _cents(upper, f0 * 7.0 / 6.0) > 8.0:
        raise SystemExit(f"FAIL pitch was not the prime pair, {pair:.2f} and {upper:.2f}")
    bent = pair * 2.0 ** (1.0 / 12.0)
    sitting = partial_energy(mixed, pair, 4.0)
    if sitting < partial_energy(mixed, bent, 4.0) * 6.0:
        raise SystemExit(f"FAIL the pair drifted off its pitch, {sitting:.1f}")
    fund = partial_energy(mixed, pair, 4.0)
    overtone = partial_energy(mixed, octave, 4.0)
    if overtone < fund * 0.18:
        raise SystemExit(f"FAIL the octave did not ring, {overtone:.1f} vs {fund:.1f}")
    weak_tone = Tone(16)
    z[:] = 0.0
    z[low] = 1.0
    z[4] = np.complex64(0.05)
    buried = weak_tone.render(SR, z, q, f0, 0.7, 0.0)
    strong_e = partial_energy(buried, weak_tone.center_hz(f0, low), 8.0)
    weak_e = partial_energy(buried, weak_tone.center_hz(f0, 4), 8.0)
    if weak_e * 8.0 > strong_e:
        raise SystemExit(f"FAIL a quiet mode still sounded, {weak_e:.1f} vs {strong_e:.1f}")
    bare = Tone(16)
    z[:] = 0.0
    q[:] = 0.0
    z[4] = 1.0
    held = bare.render(SR, z, q, f0, 0.7, 0.0)
    stray = partial_energy(held, f0, 6.0)
    home = partial_energy(held, bare.center_hz(f0, 4), 6.0)
    if stray * 4.0 > home:
        raise SystemExit(f"FAIL an extra root was added, {stray:.1f} vs {home:.1f}")
    q[4] = 1.0
    wide = Tone(16).render(SR, z, q, f0, 0.7, 1.0)
    edge_hz = bare.edge_hz(f0, 4)
    center_hz = bare.center_hz(f0, 4)
    edge_quiet = partial_energy(held, edge_hz, 6.0)
    edge_wide = partial_energy(wide, edge_hz, 6.0)
    center_wide = partial_energy(wide, center_hz, 6.0)
    if _cents(edge_hz, f0 * 5.0 / 4.0) > 8.0:
        raise SystemExit(f"FAIL ghost is {edge_hz:.2f}, not the prime harmonic")
    if edge_wide < edge_quiet * 4.0 or edge_wide < center_wide * 0.08:
        raise SystemExit(
            f"FAIL ghost did not bring in the prime, {edge_wide:.1f} vs {edge_quiet:.1f}, center {center_wide:.1f}"
        )
    knobs = knobs_from_defaults()
    field = app.Field()
    for _ in range(80):
        field.step(knobs)
    cloth_tone = Tone(field.n)
    cloth = cloth_tone.render(SR, field.z, field.q, f0, 0.7, knobs["ghost"])
    peaks = _carrier_peaks(cloth)
    voices = int(cloth_tone.voiced_modes(field.z).sum())
    if peaks < 2 or peaks > 8:
        raise SystemExit(f"FAIL the plate spoke as {peaks} pitches")
    if voices > VOICES * 2:
        raise SystemExit(f"FAIL {voices} modes stayed in the mix")
    quiet_q = np.zeros(16, np.complex64)
    fund_hz = tone.center_hz(f0, low)
    forward_z = np.zeros(16, np.complex64)
    forward_z[low] = np.complex64(1.0)
    forward = Tone(16).render(SR, forward_z, quiet_q, f0, 0.7, 0.0)
    backward_z = np.zeros(16, np.complex64)
    backward_z[low] = np.complex64(-1.0)
    backward = Tone(16).render(SR, backward_z, quiet_q, f0, 0.7, 0.0)
    d_fund = _phase_delta(forward, backward, fund_hz)
    d_oct = _phase_delta(forward, backward, fund_hz * 2.0)
    if abs(abs(d_fund) - math.pi) > 0.45:
        raise SystemExit(f"FAIL walker phase did not turn the carrier, {d_fund:.2f}")
    if abs(d_oct) > 0.55:
        raise SystemExit(f"FAIL the octave left the harmonic, {d_oct:.2f}")
    z_coin = np.zeros(16, np.complex64)
    z_coin[0] = np.complex64(1.0)
    z_coin[1] = np.complex64(1.0)
    swell = Tone(16).render(SR, z_coin, quiet_q, f0, 0.7, 0.0)
    z_coin[1] = np.complex64(-1.0)
    duck = Tone(16).render(SR, z_coin, quiet_q, f0, 0.7, 0.0)
    swell_e = partial_energy(swell, fund_hz, 4.0)
    duck_e = partial_energy(duck, fund_hz, 4.0)
    coin = swell_e / max(duck_e, 1e-8)
    if coin < 2.5:
        raise SystemExit(f"FAIL the coin did not interfere, {swell_e:.1f} vs {duck_e:.1f}")
    walked = pulse_hz(swell, fund_hz)
    if abs(walked - tone.pulse_rate(low)) / tone.pulse_rate(low) > 0.12:
        raise SystemExit(f"FAIL the walk left the bar, {walked:.2f}")
    z_side = np.zeros(16, np.complex64)
    z_side[12] = np.complex64(1.0)
    steered = Tone(16).render(SR, z_side, quiet_q, f0, 0.7, 0.0)
    left_r = float(np.sqrt(np.mean(steered[:, 0].astype(np.float64) ** 2)))
    right_r = float(np.sqrt(np.mean(steered[:, 1].astype(np.float64) ** 2)))
    if right_r < left_r * 8.0:
        raise SystemExit(f"FAIL the coin face did not take a side, L {left_r:.4f} R {right_r:.4f}")
    z_side[13] = np.complex64(1.0)
    mid = Tone(16).render(SR, z_side, quiet_q, f0, 0.7, 0.0)
    mid_l = float(np.sqrt(np.mean(mid[:, 0].astype(np.float64) ** 2)))
    mid_r = float(np.sqrt(np.mean(mid[:, 1].astype(np.float64) ** 2)))
    if min(mid_l, mid_r) <= 0.0 or max(mid_l, mid_r) > min(mid_l, mid_r) * 1.35:
        raise SystemExit(f"FAIL a balanced coin stayed panned, L {mid_l:.4f} R {mid_r:.4f}")
    write_wav(HERE / "tone_harmonic.wav", mixed[:SR])
    write_wav(HERE / "tone_open.wav", cloth)
    print(
        f"HEAR_OK  pulse {got_low:.2f}/{want_low:.2f} Hz  {got_high:.2f}/{want_high:.2f} Hz  "
        f"octave {overtone:.0f}/{fund:.0f}  depth {dip_quiet:.3f}/{dip_loud:.3f}  "
        f"prime {edge_wide:.0f}/{edge_quiet:.0f}  pitches {duo}/{peaks}  voices {voices}  rms {rms:.3f}  "
        f"coin {coin:.2f}x  phase {d_fund:.2f}",
        flush=True,
    )


def nvidia_hdmi() -> tuple[str, str]:
    """ALSA device of the NVIDIA HDMI pin that has a monitor attached.

    Returns ("hw:0,3", "MStar Demo"). The desktop has two PipeWire nodes
    with one sink name, and that sink opens the device as S32_LE. This
    monitor's EDID lists 16, 20, and 24 bit LPCM only.
    """
    root = Path("/proc/asound")
    for card_dir in sorted(root.glob("card[0-9]*")):
        codec_path = card_dir / "codec#0"
        if not codec_path.exists():
            continue
        text = codec_path.read_text(errors="replace")
        if "Nvidia" not in text and "NVIDIA" not in text:
            continue
        nodes: dict[str, str] = {}
        for chunk in text.split("Node 0x")[1:]:
            nodes[chunk[:2].lower()] = chunk
        cvt = None
        for chunk in nodes.values():
            if "Pin Complex" not in chunk.splitlines()[0] or "PD = 1" not in chunk:
                continue
            picked = re.search(r"0x([0-9a-fA-F]{2})\*", chunk)
            if picked:
                cvt = picked.group(1).lower()
                break
        if cvt is None:
            continue
        outputs = sorted(
            nid
            for nid, chunk in nodes.items()
            if chunk.splitlines() and "Audio Output" in chunk.splitlines()[0]
        )
        pcms = []
        for pcm_dir in card_dir.glob("pcm*p"):
            info = (pcm_dir / "info").read_text(errors="replace")
            name = re.search(r"^name: HDMI (\d+)", info, re.M)
            dev = re.search(r"^device: (\d+)", info, re.M)
            if name and dev:
                pcms.append((int(name.group(1)), int(dev.group(1))))
        pcms.sort()
        if cvt not in outputs or outputs.index(cvt) >= len(pcms):
            continue
        device = pcms[outputs.index(cvt)][1]
        card = int(card_dir.name.removeprefix("card"))
        nick = "HDMI"
        for eld in sorted(card_dir.glob("eld*")):
            body = eld.read_text(errors="replace")
            if "monitor_present" in body and re.search(r"monitor_present\s+1", body):
                for line in body.splitlines():
                    if line.startswith("monitor_name"):
                        nick = line.split(None, 1)[1].strip() or nick
                break
        return f"hw:{card},{device}", nick
    raise RuntimeError("no NVIDIA HDMI monitor is plugged in")


def _asound():
    lib = ctypes.CDLL("libasound.so.2")
    lib.snd_pcm_open.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.snd_pcm_open.restype = ctypes.c_int
    lib.snd_pcm_set_params.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    lib.snd_pcm_set_params.restype = ctypes.c_int
    lib.snd_pcm_writei.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    lib.snd_pcm_writei.restype = ctypes.c_long
    lib.snd_pcm_recover.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.snd_pcm_recover.restype = ctypes.c_int
    lib.snd_pcm_drop.argtypes = [ctypes.c_void_p]
    lib.snd_pcm_drop.restype = ctypes.c_int
    lib.snd_pcm_close.argtypes = [ctypes.c_void_p]
    lib.snd_pcm_close.restype = ctypes.c_int
    lib.snd_strerror.argtypes = [ctypes.c_int]
    lib.snd_strerror.restype = ctypes.c_char_p
    return lib


class HdmiVoice:
    """16-bit stereo on the NVIDIA HDMI device, not the PipeWire sink."""

    def __init__(self, tone: Tone, device: str, nick: str):
        self.tone = tone
        self.device = device
        self.nick = nick
        self.label = f"HDMI {device}  {nick}"
        self.lock = threading.Lock()
        self.z = None
        self.q = None
        self.f0 = 220.0
        self.level = 0.0
        self.ghost = 0.0
        self.alive = True
        self.error = ""
        self.lib = _asound()
        self.pcm = ctypes.c_void_p()
        err = self.lib.snd_pcm_open(ctypes.byref(self.pcm), device.encode(), 0, 0)
        if err < 0:
            raise OSError(self._err(err))
        # S16_LE = 2, RW_INTERLEAVED = 3, no resample, 200 ms latency.
        err = self.lib.snd_pcm_set_params(self.pcm, 2, 3, 2, SR, 0, 200000)
        if err < 0:
            message = self._err(err)
            self.lib.snd_pcm_close(self.pcm)
            self.pcm = ctypes.c_void_p()
            raise OSError(message)
        self.thread = threading.Thread(target=self._run, name="hdmi-tone", daemon=True)
        self.thread.start()

    def _err(self, code: int) -> str:
        text = self.lib.snd_strerror(code)
        return text.decode(errors="replace") if text else f"alsa {code}"

    def update(self, z, q, f0: float, level: float, ghost: float) -> None:
        zc = np.array(z, copy=True)
        qc = np.array(q, copy=True)
        with self.lock:
            self.z = zc
            self.q = qc
            self.f0 = float(f0)
            self.level = float(level)
            self.ghost = float(ghost)

    def _run(self) -> None:
        try:
            while self.alive:
                with self.lock:
                    z = self.z
                    q = self.q
                    f0 = self.f0
                    level = self.level
                    ghost = self.ghost
                if z is None or q is None:
                    threading.Event().wait(0.01)
                    continue
                samples = self.tone.render(CHUNK, z, q, f0, level, ghost)
                stereo = np.ascontiguousarray(speak_pcm(samples), dtype=np.int16)
                if stereo.ndim == 1:
                    stereo = np.column_stack((stereo, stereo))
                frames = stereo.size // 2
                off = 0
                base = stereo.ctypes.data
                while off < frames and self.alive:
                    ptr = ctypes.c_void_p(base + off * 4)
                    wrote = self.lib.snd_pcm_writei(self.pcm, ptr, frames - off)
                    if wrote < 0:
                        recovered = self.lib.snd_pcm_recover(self.pcm, int(wrote), 1)
                        if recovered < 0 or not self.alive:
                            self.error = self._err(int(wrote))
                            self.alive = False
                            return
                        continue
                    off += int(wrote)
        except Exception as err:
            self.error = str(err)
            self.alive = False

    def close(self) -> None:
        self.alive = False
        pcm = self.pcm
        if pcm:
            self.lib.snd_pcm_drop(pcm)
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if pcm:
            self.lib.snd_pcm_close(pcm)
            self.pcm = ctypes.c_void_p()


def open_voice(tone: Tone):
    try:
        device, nick = nvidia_hdmi()
        voice = HdmiVoice(tone, device, nick)
    except (OSError, RuntimeError) as err:
        print(f"audio off: {err}", flush=True)
        return None
    print(f"audio {voice.label}  {SR} Hz S16 stereo", flush=True)
    return voice


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="draw this many frames, save harmonics_shot.png, and quit")
    args = parser.parse_args()
    if args.selftest:
        demo_check()
        hear_check()
        return
    import pygame

    pygame.display.init()
    pygame.font.init()
    pygame.display.set_caption("Harmonics")
    screen = pygame.display.set_mode((app.FIELD + app.PANEL_W, app.FIELD + STRIP))
    font = pygame.font.SysFont("monospace", 18)
    small = pygame.font.SysFont("monospace", 13)
    clock = pygame.time.Clock()
    field = app.Field()
    knobs = knobs_from_defaults()
    tone = Tone(field.n)
    voice = open_voice(tone)
    sink = voice.label if voice is not None else "audio off"
    drag = -1
    drag_a = -1
    drag_y = 0
    drag_pos = 0.0
    paused = False
    muted = False
    demo = DialDemo()
    running = True
    drawn = 0
    dt = 0.0
    plate = pygame.Surface((app.FIELD, app.FIELD))
    while running:
        mx, my = pygame.mouse.get_pos()
        hover = app.knob_at(mx, my) if my < app.FIELD else -1
        hover_a = audio_at(mx, my)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_m:
                    muted = not muted
                elif event.key == pygame.K_r:
                    field.reseed()
                elif event.key == pygame.K_n:
                    field.force_snap = True
                elif event.key == pygame.K_s:
                    pygame.image.save(screen, str(HERE / "harmonics_shot.png"))
                elif event.key == pygame.K_d:
                    demo.on = not demo.on
                    if demo.on:
                        demo.capture(knobs)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if demo_at(*event.pos):
                    demo.on = not demo.on
                    if demo.on:
                        demo.capture(knobs)
                    drag = -1
                    drag_a = -1
                elif event.pos[1] >= app.FIELD:
                    drag_a = audio_at(*event.pos)
                    drag = -1
                    if drag_a >= 0:
                        drag_y = event.pos[1]
                        drag_pos = _audio_pos(drag_a, knobs[AUDIO[drag_a][0]])
                elif event.pos[0] < app.FIELD:
                    field.strike(event.pos[0], event.pos[1])
                else:
                    drag = app.knob_at(*event.pos)
                    drag_a = -1
                    if drag >= 0:
                        drag_y = event.pos[1]
                        drag_pos = app._pos(app.KNOBS[drag], knobs[app.KNOBS[drag][0]])
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                drag = -1
                drag_a = -1
            elif event.type == pygame.MOUSEMOTION and drag_a >= 0:
                pos = min(1.0, max(0.0, drag_pos + (drag_y - event.pos[1]) / 140.0))
                knobs[AUDIO[drag_a][0]] = _audio_value(drag_a, pos)
            elif event.type == pygame.MOUSEMOTION and drag >= 0:
                pos = min(1.0, max(0.0, drag_pos + (drag_y - event.pos[1]) / 120.0))
                knobs[app.KNOBS[drag][0]] = app._value(app.KNOBS[drag], pos)
            elif event.type == pygame.MOUSEWHEEL and hover_a == 0:
                midi = int(round(12.0 * math.log2(knobs["pitch"] / 440.0))) + event.y
                knobs["pitch"] = float(min(880.0, max(55.0, 440.0 * 2.0 ** (midi / 12.0))))
                if demo.on:
                    demo.retune("pitch", knobs)
            elif event.type == pygame.MOUSEWHEEL and hover_a == 1:
                pos = _audio_pos(1, knobs["level"])
                knobs["level"] = _audio_value(1, pos + event.y * 0.03)
                if demo.on:
                    demo.retune("level", knobs)
            elif event.type == pygame.MOUSEWHEEL and hover >= 0:
                pos = app._pos(app.KNOBS[hover], knobs[app.KNOBS[hover][0]])
                knobs[app.KNOBS[hover][0]] = app._value(app.KNOBS[hover], pos + event.y * 0.025)
                if demo.on:
                    demo.retune(app.KNOBS[hover][0], knobs)
        held: set[str] = set()
        if drag >= 0:
            held.add(app.KNOBS[drag][0])
        if drag_a >= 0:
            held.add(AUDIO[drag_a][0])
        if demo.on and not paused:
            demo.advance(dt, knobs, held)
        if not paused:
            rgb = app.frame_rgb(field, knobs)
            frame = np.ascontiguousarray(np.transpose(rgb, (1, 0, 2)))
            pygame.surfarray.blit_array(plate, frame)
            screen.blit(plate, (0, 0))
            drawn += 1
        if voice is not None:
            level = 0.0 if muted else knobs["level"]
            voice.update(field.z, field.q, knobs["pitch"], level, knobs["ghost"])
            if not voice.alive:
                print(f"audio off: {voice.error or 'hdmi stopped'}", flush=True)
                voice.close()
                voice = None
                sink = "audio off"
        hot = hover if drag < 0 else drag
        hot_a = hover_a if drag_a < 0 else drag_a
        app.draw_ui(screen, font, small, knobs, field, hot)
        draw_demo(screen, small, demo.on, demo_at(mx, my))
        draw_strip(screen, small, knobs, field, hot_a, muted, sink, tone)
        pygame.display.flip()
        if args.frames and drawn >= args.frames:
            pygame.image.save(screen, str(HERE / "harmonics_shot.png"))
            running = False
        dt = clock.tick(60) / 1000.0
    if voice is not None:
        voice.close()
    pygame.quit()


if __name__ == "__main__":
    main()

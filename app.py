#!/usr/bin/env python3
"""Standing plate.

A square membrane. Each drive is split into the part that shares the
plate's phase and the part that does not. The shared part locks into a
standing mode. The rest is the ghost, and cancel eats it.

The drive is a hyperdimensional chord: phasors bound by multiplication,
bundled by addition, rolled by permutation. A frozen log-phase net, the
same printed weights as the vision fold (cos of an address times ln of a
prime), warps that chord. Every period a Born snap keeps one mode and
burns the discarded figure into the ghost.

    python app.py
    python app.py --selftest

The harmonic tone is a separate instrument:

    python harmonics.py

Drag a knob up or down. The wheel nudges the knob under the pointer.
Click the plate to strike it. Space pauses. N snaps. S saves. R reseeds.
Esc quits.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phasefold.logphase import LogPhase

VIEW = 640
GRID = 320
FIELD = VIEW
PANEL_W = 300
D = 128
# Prime orders, so the nodal grids do not share a common cell.
MODES = (
    (3, 2), (2, 3), (5, 2), (2, 5),
    (5, 3), (3, 5), (7, 2), (2, 7),
    (7, 3), (3, 7), (7, 5), (5, 7),
    (11, 2), (2, 11), (11, 3), (3, 11),
)
# name, default, lo, hi, group
KNOBS = (
    ("drive", 0.55, 0.0, 1.4, "lock"),
    ("ring", 0.94, 0.80, 0.992, "lock"),
    ("cancel", 0.82, 0.0, 1.0, "lock"),
    ("detune", 0.16, 0.0, 1.0, "lock"),
    ("bind", 0.70, 0.0, 1.0, "chord"),
    ("roll", 3.0, 0.0, 16.0, "chord"),
    ("couple", 0.40, 0.0, 1.0, "chord"),
    ("neural", 0.45, 0.0, 1.0, "chord"),
    ("snap", 0.65, 0.0, 1.0, "snap"),
    ("residue", 0.30, 0.05, 0.9, "snap"),
    ("period", 56.0, 8.0, 140.0, "snap"),
    ("ghost", 0.85, 0.0, 1.3, "look"),
    ("palette", 0.58, 0.0, 1.0, "look"),
    ("gain", 1.25, 0.4, 2.6, "look"),
)
GROUP_RGB = {
    "lock": (226, 184, 96),
    "chord": (86, 196, 176),
    "snap": (186, 140, 230),
    "look": (220, 214, 200),
}
AMBER = np.array([1.0, 0.58, 0.18], np.float32)
FOOTER_Y = 508
Y0 = 96
DY = 60
X0 = FIELD + 74
DX = 148
RADIUS = 18


def geometry():
    out = []
    for i in range(len(KNOBS)):
        col = i % 2
        row = i // 2
        out.append((X0 + col * DX, Y0 + row * DY))
    return out


def _hsv(h, s, v):
    h = np.mod(h, 1.0)
    i = np.floor(h * 6.0).astype(np.int32) % 6
    f = h * 6.0 - np.floor(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    out = np.zeros(h.shape + (3,), np.float32)
    maps = (
        (0, v, t, p),
        (1, q, v, p),
        (2, p, v, t),
        (3, p, q, v),
        (4, t, p, v),
        (5, v, p, q),
    )
    for k, r, g, b in maps:
        m = i == k
        out[..., 0] = np.where(m, r, out[..., 0])
        out[..., 1] = np.where(m, g, out[..., 1])
        out[..., 2] = np.where(m, b, out[..., 2])
    return out


class DriveNet:
    """Two printed folds. First prime is ln(2), second is ln(3). No training."""

    def __init__(self, n_modes: int):
        self.n = n_modes
        self.fold1 = LogPhase.first(10, 32)
        self.fold2 = LogPhase.nested(32, 2, n_modes * 2)

    def __call__(self, stats: np.ndarray) -> np.ndarray:
        h = np.tanh(self.fold1.fold(np.asarray(stats, dtype=np.float64)))
        return np.tanh(self.fold2.fold(h)).astype(np.float32)


class Chord:
    def __init__(self, n_modes: int, seed: int = 4):
        rng = np.random.default_rng(seed)
        phase = rng.uniform(0.0, 2.0 * math.pi, size=(4, D))
        atoms = np.exp(1j * phase).astype(np.complex64)
        atoms /= np.linalg.norm(atoms, axis=1, keepdims=True) + 1e-8
        self.atoms = atoms
        role = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=D)).astype(np.complex64)
        self.role = role / (np.linalg.norm(role) + 1e-8)
        proj = rng.normal(size=(n_modes, D)) + 1j * rng.normal(size=(n_modes, D))
        proj /= np.linalg.norm(proj, axis=1, keepdims=True) + 1e-8
        self.proj = proj.astype(np.complex64)
        gram = (self.proj @ self.proj.conj().T).real.astype(np.float32)
        np.fill_diagonal(gram, 0.0)
        self.couple = (gram / (np.max(np.abs(gram)) + 1e-6)).astype(np.float32)
        self.gain = np.float32(math.sqrt(D) * 0.22)

    def drive(self, bind: float, roll: float, t: int) -> np.ndarray:
        bound = self.atoms[0] * self.role * self.atoms[1]
        bound /= np.linalg.norm(bound) + 1e-8
        bundle = self.atoms[2] + self.atoms[3]
        bundle /= np.linalg.norm(bundle) + 1e-8
        locked = np.float32(bind) * bound + np.float32(1.0 - bind) * bundle
        step = int(round(roll))
        if step:
            walked = np.roll(locked, (step * t) % D) * self.atoms[1]
            walked /= np.linalg.norm(walked) + 1e-8
            mixed = locked + np.float32(0.85) * walked
        else:
            mixed = locked
        mixed = mixed / (np.linalg.norm(mixed) + 1e-8)
        return (self.proj @ mixed.astype(np.complex64)) * self.gain


class Field:
    def __init__(self, seed: int = 4):
        self.modes = MODES
        self.n = len(MODES)
        nmax = max(n for pair in MODES for n in pair)
        xs = np.linspace(0.0, math.pi, GRID, dtype=np.float32)
        ns = np.arange(1, nmax + 1, dtype=np.float32)
        self.sinx = np.sin(ns[:, None] * xs[None, :]).astype(np.float32)
        self.cosx = np.cos(ns[:, None] * xs[None, :]).astype(np.float32)
        stand = []
        trav = []
        for nx, ny in MODES:
            sy = self.sinx[ny - 1][:, None]
            sx = self.sinx[nx - 1][None, :]
            cx = self.cosx[nx - 1][None, :]
            stand.append(sy * sx)
            trav.append(sy * cx)
        self.stand_pat = np.stack(stand).astype(np.float32)
        self.trav_pat = np.stack(trav).astype(np.float32)
        self.lobe = self.stand_pat * self.stand_pat
        self.z = np.zeros(self.n, np.complex64)
        self.q = np.zeros(self.n, np.complex64)
        self.chord = Chord(self.n, seed=seed)
        self.net = DriveNet(self.n)
        self.t = 0
        self.last_snap = -1
        self.snap_age = 999
        self.standing_e = 0.0
        self.ghost_e = 0.0
        self.force_snap = False
        self.rng = np.random.default_rng(1)
        self._rates = ((np.arange(self.n, dtype=np.float32) % 5) - 2.0).astype(np.float32)

    def _calm(self) -> None:
        # A short snap period and a high ring multiply the winner faster than
        # the ring decays it. Past this point the picture is already the
        # runaway pattern, and the next Born draw would see NaN.
        if not (np.isfinite(self.z).all() and np.isfinite(self.q).all()):
            self.z[:] = 0
            self.q[:] = 0
            return
        mag = float(max(np.max(np.abs(self.z)), np.max(np.abs(self.q))))
        if mag > 1.0e4:
            scale = np.float32(1.0e4 / mag)
            self.z *= scale
            self.q *= scale

    def reseed(self):
        self.chord = Chord(self.n, seed=int(self.rng.integers(0, 10_000)))
        self.z[:] = 0
        self.q[:] = 0
        self.last_snap = -1
        self.snap_age = 999

    def strike(self, x: int, y: int, power: float = 1.1):
        if not (0 <= x < VIEW and 0 <= y < VIEW):
            return
        gx = min(GRID - 1, int(x) * GRID // VIEW)
        gy = min(GRID - 1, int(y) * GRID // VIEW)
        kick = self.stand_pat[:, gy, gx].astype(np.float32) * np.float32(power)
        self.z += kick

    def step(self, knobs: dict):
        raw = self.chord.drive(knobs["bind"], knobs["roll"], self.t)
        stats = np.array(
            [
                knobs["drive"],
                knobs["bind"],
                knobs["detune"],
                knobs["cancel"],
                knobs["snap"],
                knobs["couple"],
                float(np.real(raw).mean()),
                float(np.imag(raw).mean()),
                float(np.abs(self.z).mean()),
                float(np.abs(self.q).mean()),
            ],
            dtype=np.float64,
        )
        shaped = self.net(stats)
        shaped_c = shaped[: self.n] + 1j * shaped[self.n :]
        level = np.float32(np.mean(np.abs(raw)) + 1e-4)
        neural = np.float32(knobs["neural"])
        drive = (1.0 - neural) * raw + neural * shaped_c.astype(np.complex64) * level
        # Feedback stays under the ring decay, so couple cannot run away.
        fb = np.float32(knobs["couple"] * (1.0 - knobs["ring"]) * 0.85)
        drive = drive + fb * (self.chord.couple @ self.z).astype(np.complex64)
        drive = drive * np.float32(knobs["drive"])

        mag = np.abs(self.z)
        alive = mag > np.float32(1e-3)
        unit = np.zeros_like(self.z)
        unit[alive] = self.z[alive] / mag[alive]
        coef = np.real(drive * np.conj(unit)).astype(np.float32)
        parallel = (coef * unit).astype(np.complex64)
        perp = (drive - parallel).astype(np.complex64)
        # An empty mode has no phase yet. The arriving drive becomes the lock.
        parallel = np.where(alive, parallel, drive).astype(np.complex64)
        perp = np.where(alive, perp, np.complex64(0)).astype(np.complex64)

        spin = np.exp(1j * self._rates * np.float32(knobs["detune"] * 0.045)).astype(np.complex64)
        self.z = self.z * np.float32(knobs["ring"]) * spin + parallel
        leak = np.float32(0.28 + 0.68 * (1.0 - knobs["cancel"]))
        self.q = self.q * leak + perp

        period = max(1, int(knobs["period"]))
        self._calm()
        if self.force_snap or (self.t > 0 and self.t % period == 0):
            self.force_snap = False
            power = np.abs(self.z).astype(np.float64) ** 2 + 1e-8
            sharp = 1.0 + 12.0 * float(knobs["snap"])
            logits = sharp * np.log(power)
            logits -= np.max(logits)
            prob = np.exp(logits)
            total = float(np.sum(prob))
            if not math.isfinite(total) or total <= 0.0:
                pick = int(np.argmax(power))
            else:
                prob /= total
                try:
                    pick = int(self.rng.choice(self.n, p=prob))
                except ValueError:
                    pick = int(np.argmax(prob))
            residue = np.float32(knobs["residue"])
            boost = np.float32(0.55 + knobs["snap"])
            winner = self.z[pick] * boost
            self.q = self.q + self.z * np.float32(1.0 - residue)
            self.z = self.z * residue
            self.z[pick] = winner
            self.last_snap = pick
            self.snap_age = 0
        else:
            self.snap_age += 1
        self._calm()
        self.standing_e = float(np.mean(np.abs(self.z)))
        self.ghost_e = float(np.mean(np.abs(self.q)))
        self.t += 1

    def raster(self, knobs: dict) -> np.ndarray:
        zabs = np.abs(self.z).astype(np.float32)
        hues = np.angle(self.z).astype(np.float32) / np.float32(2.0 * math.pi)
        hues = np.mod(hues + np.float32(knobs["palette"]), 1.0)
        cols = _hsv(hues, np.full(self.n, 0.94, np.float32), np.ones(self.n, np.float32))
        energy = self.lobe * zabs[:, None, None]
        ink = np.tensordot(energy, cols, axes=(0, 0)).astype(np.float32)
        peak = np.max(ink, axis=2, keepdims=True) + 1e-6
        col = ink / peak
        acc = np.tensordot(self.z.astype(np.complex64), self.stand_pat, axes=(0, 0))
        amp = np.abs(acc).astype(np.float32)
        ref = float(amp.mean() + 1e-6)
        rel = amp / ref

        def band(level: float) -> np.ndarray:
            return np.clip((rel - level) / 0.045 + 0.5, 0.0, 1.0).astype(np.float32)

        b1 = band(0.28)
        b2 = band(0.85)
        b3 = band(1.45)
        raw = (0.34 * b1 + 0.40 * b2 + 0.28 * b3) * np.float32(knobs["gain"] / 1.15)
        shade = np.float32(0.9) * (1.0 - np.exp(-raw))
        rgb = col * shade[..., None]
        edge = (
            np.abs(np.diff(b1, axis=1, prepend=b1[:, :1]))
            + np.abs(np.diff(b1, axis=0, prepend=b1[:1, :]))
            + np.abs(np.diff(b3, axis=1, prepend=b3[:, :1]))
            + np.abs(np.diff(b3, axis=0, prepend=b3[:1, :]))
        )
        edge = np.clip(edge, 0.0, 1.0)
        rgb = rgb + edge[..., None] * np.array([0.82, 0.88, 0.94], np.float32)
        trav = np.tensordot(self.q.astype(np.complex64), self.trav_pat, axes=(0, 0))
        grel = np.abs(trav).astype(np.float32) / ref
        ghost = np.clip((grel - 0.34) / 0.05 + 0.5, 0.0, 1.0)
        ghost = np.clip(ghost * np.float32(knobs["ghost"]), 0.0, 1.0)
        gedge = np.abs(np.diff(ghost, axis=1, prepend=ghost[:, :1])) + np.abs(
            np.diff(ghost, axis=0, prepend=ghost[:1, :])
        )
        gedge = np.clip(gedge, 0.0, 1.0)
        cover = np.clip(ghost * np.float32(0.62), 0.0, 1.0)
        rgb = rgb * (1.0 - cover[..., None]) + AMBER * cover[..., None]
        rgb = rgb + gedge[..., None] * AMBER * np.float32(0.7)
        if 0 <= self.last_snap and self.snap_age < 14:
            punch = np.clip((self.lobe[self.last_snap] - 0.35) / 0.08, 0.0, 1.0)
            flash = np.float32((14 - self.snap_age) / 14.0) * punch
            rgb = rgb + flash[..., None] * np.array([0.7, 0.84, 1.0], np.float32)
        rgb = np.clip(rgb, 0.0, 1.0)
        if VIEW == GRID * 2:
            rgb = _upsample2(rgb)
        elif VIEW != GRID:
            rgb = np.repeat(np.repeat(rgb, VIEW // GRID, axis=0), VIEW // GRID, axis=1)
        return (rgb * 255.0 + 0.5).astype(np.uint8)


def _upsample2(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    out = np.empty((h * 2, w * 2) + img.shape[2:], np.float32)
    right = np.empty_like(img)
    down = np.empty_like(img)
    diag = np.empty_like(img)
    right[:, :-1] = (img[:, :-1] + img[:, 1:]) * 0.5
    right[:, -1] = img[:, -1]
    down[:-1] = (img[:-1] + img[1:]) * 0.5
    down[-1] = img[-1]
    diag[:-1, :-1] = (img[:-1, :-1] + img[:-1, 1:] + img[1:, :-1] + img[1:, 1:]) * 0.25
    diag[:-1, -1] = down[:-1, -1]
    diag[-1, :-1] = right[-1, :-1]
    diag[-1, -1] = img[-1, -1]
    out[0::2, 0::2] = img
    out[0::2, 1::2] = right
    out[1::2, 0::2] = down
    out[1::2, 1::2] = diag
    return out


def _pos(defn, value: float) -> float:
    _name, _cur, lo, hi, _group = defn
    if hi <= lo:
        return 0.0
    return min(1.0, max(0.0, (value - lo) / (hi - lo)))


def _value(defn, pos: float) -> float:
    _name, _cur, lo, hi, _group = defn
    return lo + (hi - lo) * min(1.0, max(0.0, pos))


def knobs_from_defaults() -> dict:
    return {name: cur for name, cur, _lo, _hi, _group in KNOBS}


def knob_at(mx: int, my: int) -> int:
    for i, (cx, cy) in enumerate(geometry()):
        if (mx - cx) ** 2 + (my - cy) ** 2 <= 26 ** 2:
            return i
        if cx - 40 <= mx <= cx + 40 and cy + RADIUS + 2 <= my <= cy + RADIUS + 18:
            return i
    return -1


def _fmt(name: str, value: float) -> str:
    if name == "period":
        return f"{value:.0f}"
    if name == "roll":
        return f"{value:.1f}"
    return f"{value:.2f}"


def _tick(cx, cy, pos):
    theta = -math.pi * 0.75 + pos * math.pi * 1.5
    s = math.sin(theta)
    c = -math.cos(theta)
    inner = RADIUS - 8
    outer = RADIUS - 2
    return (cx + int(s * inner), cy + int(c * inner)), (cx + int(s * outer), cy + int(c * outer))


def _arc_points(cx, cy, radius, pos, steps):
    pts = []
    for k in range(steps + 1):
        t = pos * k / steps
        theta = -math.pi * 0.75 + t * math.pi * 1.5
        pts.append((cx + int(math.sin(theta) * radius), cy + int(-math.cos(theta) * radius)))
    return pts


def draw_ui(surface, font, small, knobs, field: Field, hot: int):
    import pygame

    surface.fill((14, 16, 20), pygame.Rect(FIELD, 0, PANEL_W, FIELD))
    pygame.draw.line(surface, (54, 60, 68), (FIELD, 0), (FIELD, FIELD))
    surface.blit(font.render("STANDING", True, (232, 228, 214)), (FIELD + 16, 10))
    surface.blit(small.render("what does not lock is cancelled", True, (148, 154, 146)), (FIELD + 16, 32))
    legend = (("lock", GROUP_RGB["lock"]), ("chord", GROUP_RGB["chord"]), ("snap", GROUP_RGB["snap"]), ("picture", GROUP_RGB["look"]))
    x = FIELD + 16
    for word, color in legend:
        img = small.render(word, True, color)
        surface.blit(img, (x, 52))
        x += img.get_width() + 14
    for i, defn in enumerate(KNOBS):
        name, _cur, _lo, _hi, group = defn
        cx, cy = geometry()[i]
        pos = _pos(defn, knobs[name])
        accent = GROUP_RGB[group]
        if i == hot:
            accent = tuple(min(255, c + 40) for c in accent)
        pygame.draw.circle(surface, (24, 28, 32), (cx, cy), RADIUS)
        track = _arc_points(cx, cy, RADIUS - 1, 1.0, 28)
        if len(track) > 1:
            pygame.draw.lines(surface, (58, 64, 70), False, track, 2)
        filled = _arc_points(cx, cy, RADIUS - 1, pos, max(2, int(28 * pos)))
        if len(filled) > 1:
            pygame.draw.lines(surface, accent, False, filled, 2)
        a, b = _tick(cx, cy, pos)
        pygame.draw.line(surface, accent, a, b, 2)
        label = small.render(name, True, (214, 216, 208))
        val = small.render(_fmt(name, knobs[name]), True, accent)
        surface.blit(val, (cx - val.get_width() // 2, cy - val.get_height() // 2))
        surface.blit(label, (cx - label.get_width() // 2, cy + RADIUS + 3))
    snap_s = "none"
    if field.last_snap >= 0:
        nx, ny = field.modes[field.last_snap]
        snap_s = f"{nx},{ny}"
    lines = (
        f"standing {field.standing_e:.3f}  ghost {field.ghost_e:.3f}",
        f"snap {snap_s}",
        "drag a knob, or the wheel",
        "click the plate to strike",
        "space pause    n snap    s save",
        "r reseed    esc quit",
    )
    for i, text in enumerate(lines):
        surface.blit(small.render(text, True, (176, 182, 172)), (FIELD + 16, FOOTER_Y + i * 16))


def frame_rgb(field: Field, knobs: dict) -> np.ndarray:
    field.step(knobs)
    return field.raster(knobs)


def _layout_ok() -> None:
    for cx, cy in geometry():
        if cx - RADIUS < FIELD + 8 or cx + RADIUS > FIELD + PANEL_W - 8:
            raise SystemExit(f"FAIL knob x={cx} leaves the panel")
        if cy - RADIUS < 72:
            raise SystemExit(f"FAIL knob y={cy} covers the title")
        if cy + RADIUS + 22 > FOOTER_Y:
            raise SystemExit(f"FAIL knob y={cy} covers the footer")
    centers = geometry()
    for i in range(0, len(centers) - 2):
        if centers[i][1] + RADIUS + 20 >= centers[i + 2][1] - RADIUS:
            raise SystemExit("FAIL knob labels run into the next row")
    if FOOTER_Y + 6 * 16 > FIELD - 8:
        raise SystemExit("FAIL footer leaves the window")


def selftest() -> None:
    _layout_ok()
    field = Field()
    locked = knobs_from_defaults()
    locked["cancel"] = 1.0
    locked["detune"] = 0.0
    locked["roll"] = 0.0
    locked["snap"] = 0.0
    locked["period"] = 10_000
    for _ in range(70):
        field.step(locked)
    if not math.isfinite(field.standing_e) or field.standing_e < 0.05:
        raise SystemExit(f"FAIL standing energy {field.standing_e:.4f} did not build")
    if field.ghost_e > field.standing_e * 0.45:
        raise SystemExit(
            f"FAIL cancel left ghost {field.ghost_e:.4f} beside standing {field.standing_e:.4f}"
        )
    open_field = Field()
    loose = knobs_from_defaults()
    loose["cancel"] = 0.0
    loose["detune"] = 1.0
    loose["roll"] = 8.0
    loose["snap"] = 0.0
    loose["period"] = 10_000
    for _ in range(70):
        open_field.step(loose)
    if open_field.ghost_e < field.ghost_e * 2.0:
        raise SystemExit(
            f"FAIL open field ghost {open_field.ghost_e:.4f} did not rise over locked {field.ghost_e:.4f}"
        )
    neural_off = Field()
    neural_on = Field()
    off = knobs_from_defaults()
    off["neural"] = 0.0
    off["period"] = 10_000
    on = dict(off)
    on["neural"] = 1.0
    for _ in range(25):
        neural_off.step(off)
        neural_on.step(on)
    gap = float(np.mean(np.abs(neural_off.z - neural_on.z)))
    if gap < 1e-3:
        raise SystemExit("FAIL the log-phase net did not move the plate")
    show = Field()
    base = knobs_from_defaults()
    base["period"] = 10_000
    rgb = None
    for _ in range(48):
        rgb = frame_rgb(show, base)
    other = dict(base)
    other["bind"] = 0.0
    other["palette"] = 0.08
    show2 = Field()
    rgb2 = None
    for _ in range(48):
        rgb2 = frame_rgb(show2, other)
    diff = float(np.mean(np.abs(rgb.astype(np.int16) - rgb2.astype(np.int16))))
    if diff < 1.0:
        raise SystemExit("FAIL knobs did not change the picture")
    rgb_lock = field.raster(locked)
    rgb_open = open_field.raster(loose)
    warmth_lock = float(rgb_lock[..., 0].mean() - rgb_lock[..., 2].mean())
    warmth_open = float(rgb_open[..., 0].mean() - rgb_open[..., 2].mean())
    if warmth_open < warmth_lock + 4.0:
        raise SystemExit(
            f"FAIL open cancel did not warm the plate, lock {warmth_lock:.1f} open {warmth_open:.1f}"
        )
    if float(rgb_lock.std()) < 8.0:
        raise SystemExit(f"FAIL picture has no structure, std {rgb_lock.std():.2f}")
    if float(rgb_lock.mean()) < 4.0 or float(rgb_lock.mean()) > 220.0:
        raise SystemExit(f"FAIL frame mean {rgb_lock.mean():.1f}")
    hot = knobs_from_defaults()
    hot["drive"] = 1.4
    hot["ring"] = 0.992
    hot["cancel"] = 0.0
    hot["couple"] = 1.0
    hot["snap"] = 1.0
    hot["residue"] = 0.9
    hot["period"] = 8.0
    raced = Field()
    for _ in range(1500):
        raced.strike(120, 80)
        raced.step(hot)
    if not (np.isfinite(raced.z).all() and np.isfinite(raced.q).all()):
        raise SystemExit("FAIL the field overflowed")
    if float(max(np.max(np.abs(raced.z)), np.max(np.abs(raced.q)))) > 1.0e4 + 1.0:
        raise SystemExit("FAIL the field ran away")
    snap = Field()
    snapped = knobs_from_defaults()
    snapped["period"] = 36
    rgb3 = None
    for _ in range(37):
        rgb3 = frame_rgb(snap, snapped)
    play = Field()
    playing = knobs_from_defaults()
    rgb_play = None
    for _ in range(90):
        rgb_play = frame_rgb(play, playing)
    Image.fromarray(rgb_lock, "RGB").save(HERE / "preview_lock.png")
    Image.fromarray(rgb_open, "RGB").save(HERE / "preview_open.png")
    Image.fromarray(rgb3, "RGB").save(HERE / "preview_snap.png")
    Image.fromarray(rgb_play, "RGB").save(HERE / "preview_play.png")
    t0 = time.perf_counter()
    for _ in range(20):
        frame_rgb(show, base)
    step_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(
        f"SELFTEST_OK  standing {field.standing_e:.4f}  ghost {field.ghost_e:.4f}  "
        f"open-ghost {open_field.ghost_e:.4f}  neural {gap:.4f}  knob-diff {diff:.2f}  "
        f"mean {float(rgb_lock.mean()):.1f}  std {float(rgb_lock.std()):.1f}  "
        f"warm {warmth_lock:.1f}/{warmth_open:.1f}  step {step_ms:.1f} ms",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="draw this many frames, save shot.png, and quit")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    import pygame

    pygame.display.init()
    pygame.font.init()
    pygame.display.set_caption("Standing")
    screen = pygame.display.set_mode((FIELD + PANEL_W, FIELD))
    font = pygame.font.SysFont("monospace", 18)
    small = pygame.font.SysFont("monospace", 13)
    clock = pygame.time.Clock()
    field = Field()
    knobs = knobs_from_defaults()
    drag = -1
    drag_y = 0
    drag_pos = 0.0
    paused = False
    running = True
    drawn = 0
    plate = pygame.Surface((FIELD, FIELD))
    while running:
        hover = knob_at(*pygame.mouse.get_pos())
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    field.reseed()
                elif event.key == pygame.K_n:
                    field.force_snap = True
                elif event.key == pygame.K_s:
                    pygame.image.save(screen, str(HERE / "shot.png"))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if event.pos[0] < FIELD and event.pos[1] < FIELD:
                    field.strike(event.pos[0], event.pos[1])
                else:
                    drag = knob_at(*event.pos)
                    if drag >= 0:
                        drag_y = event.pos[1]
                        drag_pos = _pos(KNOBS[drag], knobs[KNOBS[drag][0]])
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                drag = -1
            elif event.type == pygame.MOUSEMOTION and drag >= 0:
                pos = min(1.0, max(0.0, drag_pos + (drag_y - event.pos[1]) / 120.0))
                knobs[KNOBS[drag][0]] = _value(KNOBS[drag], pos)
            elif event.type == pygame.MOUSEWHEEL and hover >= 0:
                pos = _pos(KNOBS[hover], knobs[KNOBS[hover][0]])
                knobs[KNOBS[hover][0]] = _value(KNOBS[hover], pos + event.y * 0.025)
        if not paused:
            rgb = frame_rgb(field, knobs)
            frame = np.ascontiguousarray(np.transpose(rgb, (1, 0, 2)))
            pygame.surfarray.blit_array(plate, frame)
            screen.blit(plate, (0, 0))
            drawn += 1
        draw_ui(screen, font, small, knobs, field, hover if drag < 0 else drag)
        pygame.display.flip()
        if args.frames and drawn >= args.frames:
            pygame.image.save(screen, str(HERE / "shot.png"))
            running = False
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()

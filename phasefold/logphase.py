"""Log-phase neurons. Integer address → printed weight → a new phase.

W[ℓ, k] = cos(a_ℓ · ln(p) · b_k)  in float64.
p=2 first fold. p=3,5,7,… when folding already-folded signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .primes import is_prime, nth_prime


def _addr(n: int, given) -> np.ndarray:
    if given is None:
        return np.arange(1, n + 1, dtype=np.int64)
    a = np.asarray(given, dtype=np.int64).reshape(-1)
    if a.size != n:
        raise ValueError(f"need {n} addresses, got {a.size}")
    if np.any(a == 0):
        raise ValueError("address 0 is a DC row (cos 0 = 1)")
    if len(set(int(v) for v in a)) != n:
        raise ValueError("duplicate addresses lock two neurons in phase")
    return a


def log_prime(p: int) -> np.float64:
    p = int(p)
    if not is_prime(p):
        raise ValueError(f"{p} is not prime; nested folds use ln(2), ln(3), ln(5), …")
    return np.float64(np.log(np.float64(p)))


def phase_matrix(addr_out: np.ndarray, addr_in: np.ndarray, p: int = 2) -> np.ndarray:
    """n_out × n_in float64. Log sits in the phase, not as a rank-1 gain."""
    ao = np.asarray(addr_out, dtype=np.float64).reshape(-1, 1)
    ai = np.asarray(addr_in, dtype=np.float64).reshape(1, -1)
    return np.cos(ao * log_prime(p) * ai).astype(np.float64, copy=False)


def trap_xln(n: int) -> np.ndarray:
    """Rank-1 trap: k · ln(ℓ). Kept so the exam can fail it."""
    ell = np.arange(n, dtype=np.float64) + 2.0
    k = np.arange(n, dtype=np.float64) + 1.0
    return np.log(ell)[:, None] * k[None, :]


@dataclass
class LogPhase:
    """n inputs → k phase-neurons. Addresses are integers. W is printed."""

    n: int
    k: int
    p: int = 2
    addr_in: np.ndarray | None = None
    addr_out: np.ndarray | None = None
    W: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.n = int(self.n)
        self.k = int(self.k)
        self.p = int(self.p)
        self.addr_in = _addr(self.n, self.addr_in)
        self.addr_out = _addr(self.k, self.addr_out)
        self.W = phase_matrix(self.addr_out, self.addr_in, self.p)
        if self.W.dtype != np.float64:
            raise TypeError("LogPhase W must be float64")

    @classmethod
    def first(cls, n: int, k: int | None = None, addr_in=None, addr_out=None) -> "LogPhase":
        return cls(n=n, k=n if k is None else k, p=2, addr_in=addr_in, addr_out=addr_out)

    @classmethod
    def nested(cls, n: int, depth: int, k: int | None = None) -> "LogPhase":
        """depth=1 → ln(2), depth=2 → ln(3), … successive primes."""
        if depth < 1:
            raise ValueError("depth starts at 1")
        return cls(n=n, k=n if k is None else k, p=nth_prime(depth - 1))

    def fold(self, x: np.ndarray) -> np.ndarray:
        v = np.asarray(x, dtype=np.float64).reshape(-1)
        if v.size != self.n:
            raise ValueError(f"expected {self.n}-vector")
        return self.W @ v

    def unfold(self, y: np.ndarray) -> np.ndarray:
        yv = np.asarray(y, dtype=np.float64).reshape(-1)
        if yv.size != self.k:
            raise ValueError(f"expected {self.k}-vector")
        rows, cols = self.W.shape
        if rows == cols:
            return np.linalg.solve(self.W, yv)
        # Fat or skinny: Moore–Penrose. One row is the n→1 write.
        return np.linalg.lstsq(self.W, yv, rcond=None)[0]

    def formula(self) -> str:
        cond = float(np.linalg.cond(self.W)) if self.k == self.n else float("nan")
        cbit = f"  cond={cond:.4g}" if self.k == self.n else ""
        return (
            f"LogPhase  {self.n}→{self.k}  p={self.p}  ln({self.p})  "
            f"W=cos(a ln(p) b)  float64{cbit}  trained=0"
        )


def nest(x: np.ndarray, n: int, depths: tuple[int, ...]) -> tuple[np.ndarray, list[LogPhase]]:
    """Fold x through successive log primes. Unfold by reversing the list."""
    y = np.asarray(x, dtype=np.float64).reshape(-1)
    layers = []
    for d in depths:
        layer = LogPhase.nested(n, d)
        y = layer.fold(y)
        layers.append(layer)
    return y, layers


def unnest(y: np.ndarray, layers: list[LogPhase]) -> np.ndarray:
    x = np.asarray(y, dtype=np.float64).reshape(-1)
    for layer in reversed(layers):
        x = layer.unfold(x)
    return x

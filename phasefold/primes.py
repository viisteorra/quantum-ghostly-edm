"""Primes for the log-phase fold.

nth_prime is 0-based: 0 is 2, 1 is 3. Nested folds walk that list.
"""

from __future__ import annotations

_PRIME_TABLE = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
    67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137,
    139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211,
    223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283,
    293,
)


def nth_prime(i: int) -> int:
    """0-based: 0→2, 1→3, 2→5, … Used as log-phase depth."""
    if i < 0 or i >= len(_PRIME_TABLE):
        raise ValueError(f"prime index {i} out of table")
    return int(_PRIME_TABLE[i])


def is_prime(p: int) -> bool:
    return int(p) in _PRIME_TABLE

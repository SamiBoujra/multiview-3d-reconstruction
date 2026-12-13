"""Explicitly seeded random number generation.

Every random draw in the project goes through a ``numpy.random.Generator``
created here. A single integer seed is expanded into *named, independent*
streams so that, for example, enabling observation noise does not change the
generated 3D points (each consumer draws from its own stream).

Stream derivation: ``SeedSequence(entropy=seed, spawn_key=(crc32(name),))``.
This is stable across runs, platforms and NumPy versions that keep the
documented ``SeedSequence``/``PCG64`` algorithms.
"""

from __future__ import annotations

import zlib

import numpy as np


def stream_rng(seed: int, name: str) -> np.random.Generator:
    """Return an independent PCG64 generator for the named stream."""
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    key = zlib.crc32(name.encode("utf-8"))
    ss = np.random.SeedSequence(entropy=int(seed), spawn_key=(key,))
    return np.random.Generator(np.random.PCG64(ss))

"""Resolve run seeds once, then derive independent reproducible streams."""

from secrets import randbits

import numpy as np


def resolve_seed(seed: int | None) -> int:
    if seed is None:
        # JAX keys accept a 32-bit seed; use OS entropy for the run root.
        return randbits(32)
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return seed


def spawn_seeds(seed: int, count: int, *, offset: int = 0) -> tuple[int, ...]:
    """Deterministic independent child streams; offset identifies a restart."""
    sequence = np.random.SeedSequence(seed, spawn_key=(offset,))
    return tuple(int(child.generate_state(1)[0]) for child in sequence.spawn(count))

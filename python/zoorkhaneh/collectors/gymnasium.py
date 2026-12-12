"""Shared Gymnasium action coordinates and immutable actor snapshots."""

from typing import Any, SupportsInt, cast

import gymnasium as gym
import numpy as np
from numpy.typing import ArrayLike
from pydantic.dataclasses import dataclass

from ..config import CONFIG, Probability


class ActionSpace:
    def __init__(self, space: gym.Space) -> None:
        assert isinstance(space, (gym.spaces.Discrete, gym.spaces.Box))
        if isinstance(space, gym.spaces.Discrete):
            assert space.start == 0, "actions index the value vector directly"
        else:
            assert len(space.shape) == 1, "continuous actions must be flat"
            assert np.isfinite(space.low).all()
            assert np.isfinite(space.high).all()
            assert np.all(space.low < space.high), "normalization requires nonzero action ranges"
        self._space = space

    @property
    def dim(self) -> int:
        space = self._space
        return (
            int(space.n) if isinstance(space, gym.spaces.Discrete) else space.shape[0]
        )

    @property
    def discrete(self) -> bool:
        return isinstance(self._space, gym.spaces.Discrete)

    def native(self, action: ArrayLike) -> int | np.ndarray:
        space = self._space
        if isinstance(space, gym.spaces.Discrete):
            return int(cast(SupportsInt, action))
        return (
            space.low
            + (np.clip(action, -1.0, 1.0) + 1.0) * (space.high - space.low) / 2
        ).astype(space.dtype)

    def normalize(self, action: ArrayLike) -> np.int32 | np.ndarray:
        space = self._space
        if isinstance(space, gym.spaces.Discrete):
            return np.int32(cast(SupportsInt, action))
        return np.clip(
            2 * (np.asarray(action) - space.low) / (space.high - space.low) - 1, -1, 1
        ).astype(np.float32)


@dataclass(frozen=True, config=CONFIG)
class ActorSnapshot:
    version: int
    actor: Any
    gamma: Probability

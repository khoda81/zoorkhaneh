"""Resolve an experiment's Python model definition."""

from dataclasses import dataclass
from importlib import import_module

import gymnasium as gym
import numpy as np

from .algorithms.discrete import DiscretePolicy


@dataclass(frozen=True)
class ModelSpec:
    module: str
    obs_shape: tuple[int, ...]
    num_actions: int

    # Immutable description for hashing and JSON snapshot metadata. Missing
    # bounds are reserved for old snapshots which recorded only a shape.
    obs_dtype: str = "float32"
    obs_low: tuple[int | float | str, ...] | None = None
    obs_high: tuple[int | float | str, ...] | None = None

    @classmethod
    def from_space(cls, module: str, space: gym.spaces.Box, num_actions: int) -> "ModelSpec":
        def bounds(array):
            # Store a uniform bound only once, and encode infinity as a
            # string so the metadata is valid JSON even for unbounded Boxes.
            flat = array.reshape(-1)
            if np.all(flat == flat[0]):
                flat = flat[:1]
            return tuple(str(x) if not np.isfinite(x) else x for x in flat.tolist())

        return cls(
            module, tuple(space.shape), num_actions, space.dtype.name,
            bounds(space.low), bounds(space.high),
        )

    @classmethod
    def from_dict(cls, spec: dict) -> "ModelSpec":
        return cls(
            spec["module"], tuple(spec["obs_shape"]), spec["num_actions"],
            spec.get("obs_dtype", "float32"),
            None if spec.get("obs_low") is None else tuple(spec["obs_low"]),
            None if spec.get("obs_high") is None else tuple(spec["obs_high"]),
        )

    def observation_space(self) -> gym.spaces.Box:
        def bound(values, fallback):
            if values is None:
                return fallback
            if len(values) == 1:
                return np.asarray(values[0], dtype=self.obs_dtype).item()
            return np.asarray(values, dtype=self.obs_dtype).reshape(self.obs_shape)

        return gym.spaces.Box(
            low=bound(self.obs_low, -np.inf),
            high=bound(self.obs_high, np.inf),
            shape=self.obs_shape, dtype=np.dtype(self.obs_dtype),
        )

    def compatible(self, other: "ModelSpec") -> bool:
        if self == other:
            return True
        # The old bundled models only used shape, so legacy snapshots may
        # be reloaded into those models without inventing their old bounds.
        return (
            self.module == other.module
            and self.module in ("zoorkhaneh.models.mlp", "zoorkhaneh.models.carracing")
            and self.obs_shape == other.obs_shape
            and self.num_actions == other.num_actions
            and (self.obs_low is None or other.obs_low is None)
        )

    def build(self, observation_space: gym.spaces.Box | None = None) -> DiscretePolicy:
        if observation_space is None:
            observation_space = self.observation_space()
        policy = import_module(self.module).make_policy(observation_space, self.num_actions)
        if not isinstance(policy, DiscretePolicy) or policy.num_actions != self.num_actions:
            raise ValueError("model module must return a matching DiscretePolicy")
        return policy


def legacy_module(spec: dict) -> str:
    """Only migrate the two known native latent model layouts."""
    if spec.get("critic") != "latent" or spec.get("initializer") != "native" or spec.get("latent_dim") != 1:
        raise ValueError("legacy snapshot requires the latent-q branch or explicit conversion")
    architecture = spec["architecture"]
    hidden = tuple(spec["hidden"])
    if architecture == "silu" and hidden == (64, 64):
        return "zoorkhaneh.models.mlp"
    if architecture == "cnn" and hidden == (256, 256):
        return "zoorkhaneh.models.carracing"
    raise ValueError("legacy model layout has no built-in migration; use latent-q")

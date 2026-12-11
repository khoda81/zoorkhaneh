"""Resolve an experiment's Python model definition."""

from dataclasses import dataclass
from importlib import import_module

import gymnasium as gym
import jax
import warnings
import numpy as np

from .algorithms.discrete import DiscretePolicy


@dataclass(frozen=True)
class ObservationTree:
    """Immutable Gym space metadata; the learner only receives its layout."""

    kind: str
    shape: tuple[int, ...] = ()
    dtype: str = "float32"
    low: tuple | None = None
    high: tuple | None = None
    keys: tuple[str, ...] = ()
    children: tuple["ObservationTree", ...] = ()

    @classmethod
    def from_space(cls, space):
        if isinstance(space, gym.spaces.Box):
            def bounds(array):
                flat = array.reshape(-1)
                if not flat.size:
                    raise ValueError("empty Box observation")
                if np.all(flat == flat[0]):
                    flat = flat[:1]
                return tuple(str(x) if not np.isfinite(x) else x for x in flat.tolist())
            return cls("box", tuple(space.shape), space.dtype.name,
                       bounds(space.low), bounds(space.high))
        if isinstance(space, gym.spaces.Dict):
            if not space.spaces or not all(isinstance(k, str) for k in space.spaces):
                raise ValueError("expected a nonempty Dict with string keys")
            keys = tuple(sorted(space.spaces))
            return cls("dict", keys=keys, children=tuple(cls.from_space(space.spaces[k]) for k in keys))
        if isinstance(space, gym.spaces.Tuple) and space.spaces:
            return cls("tuple", children=tuple(cls.from_space(child) for child in space.spaces))
        raise ValueError(f"unsupported observation space: {type(space).__name__}; expected Box leaves")

    @classmethod
    def from_dict(cls, data):
        return cls(data["kind"], tuple(data["shape"]), data["dtype"],
                   None if data["low"] is None else tuple(data["low"]),
                   None if data["high"] is None else tuple(data["high"]),
                   tuple(data["keys"]), tuple(cls.from_dict(child) for child in data["children"]))

    def map(self, leaf):
        if self.kind == "box":
            return leaf(self)
        children = tuple(child.map(leaf) for child in self.children)
        if self.kind == "tuple":
            return children
        if self.kind == "dict":
            return dict(zip(self.keys, children, strict=True))
        raise ValueError(f"invalid observation kind: {self.kind}")

    def storage_spec(self):
        return self.map(lambda box: jax.ShapeDtypeStruct(box.shape, np.dtype(box.dtype)))

    def space(self):
        if self.kind == "box":
            return _box(self.shape, self.dtype, self.low, self.high)
        children = tuple(child.space() for child in self.children)
        if self.kind == "dict":
            return gym.spaces.Dict(dict(zip(self.keys, children, strict=True)))
        if self.kind == "tuple":
            return gym.spaces.Tuple(children)
        raise ValueError(f"invalid observation kind: {self.kind}")


def _box(shape, dtype, low, high):
    def bound(values, fallback):
        if values is None:
            return fallback
        if len(values) == 1:
            return np.asarray(values[0], dtype=dtype).item()
        return np.asarray(values, dtype=dtype).reshape(shape)
    return gym.spaces.Box(low=bound(low, -np.inf), high=bound(high, np.inf),
                          shape=shape, dtype=np.dtype(dtype))


@dataclass(frozen=True)
class ModelSpec:
    module: str
    obs_shape: tuple[int, ...] | None
    num_actions: int

    # Immutable description for hashing and JSON snapshot metadata. Missing
    # bounds are reserved for old snapshots which recorded only a shape.
    obs_dtype: str = "float32"
    obs_low: tuple[int | float | str, ...] | None = None
    obs_high: tuple[int | float | str, ...] | None = None
    obs_tree: ObservationTree | None = None

    @classmethod
    def from_space(cls, module: str, space: gym.Space, num_actions: int) -> "ModelSpec":
        tree = ObservationTree.from_space(space)
        if tree.kind == "box":
            return cls(module, tree.shape, num_actions, tree.dtype, tree.low, tree.high)
        return cls(module, None, num_actions, obs_tree=tree)

    @classmethod
    def from_dict(cls, spec: dict) -> "ModelSpec":
        return cls(
            spec["module"], None if spec["obs_shape"] is None else tuple(spec["obs_shape"]), spec["num_actions"],
            spec.get("obs_dtype", "float32"),
            None if spec.get("obs_low") is None else tuple(spec["obs_low"]),
            None if spec.get("obs_high") is None else tuple(spec["obs_high"]),
            None if spec.get("obs_tree") is None else ObservationTree.from_dict(spec["obs_tree"]),
        )

    def observation_space(self) -> gym.Space:
        if self.obs_tree is not None:
            return self.obs_tree.space()
        return _box(self.obs_shape, self.obs_dtype, self.obs_low, self.obs_high)

    def storage_spec(self):
        if self.obs_tree is not None:
            return self.obs_tree.storage_spec()
        return jax.ShapeDtypeStruct(self.obs_shape, np.dtype(self.obs_dtype))

    def validate_environment(self, env):
        if (not isinstance(env.action_space, gym.spaces.Discrete) or env.action_space.start != 0
                or not self.compatible(ModelSpec.from_space(
                    self.module, env.observation_space, int(env.action_space.n)))):
            raise ValueError("environment and policy spaces do not match")

    def compatible(self, other: "ModelSpec") -> bool:
        if self == other:
            return True
        # The old bundled models only used shape, so legacy snapshots may
        # be reloaded into those models without inventing their old bounds.
        return (
            self.obs_tree is None and other.obs_tree is None
            and self.obs_dtype == other.obs_dtype
            and self.module == other.module
            and self.module in ("zoorkhaneh.models.mlp", "zoorkhaneh.models.carracing")
            and self.obs_shape == other.obs_shape
            and self.num_actions == other.num_actions
            and (self.obs_low is None or other.obs_low is None)
        )

    def build(self, observation_space: gym.Space | None = None) -> DiscretePolicy:
        if observation_space is None:
            observation_space = self.observation_space()
        policy = import_module(self.module).make_policy(observation_space, self.num_actions)
        assert isinstance(policy, DiscretePolicy)
        assert policy.num_actions == self.num_actions, "model must match the environment action count"
        return policy


def actor_environment(actor_env, override):
    if override is not None and override != actor_env:
        warnings.warn(f"overriding actor environment {actor_env!r} with {override!r}", stacklevel=2)
    return actor_env if override is None else override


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

"""Resolve an experiment's Python model definition."""

import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import gymnasium as gym
import jax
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
    n: int = 0
    start: int = 0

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
        if isinstance(space, gym.spaces.Discrete):
            n, start = int(space.n), int(space.start)
            # Gym Discrete defaults to int64, whereas JAX commonly runs
            # with x64 disabled. Preserve category IDs exactly in int32.
            if not 0 < n < 2**31 or not -2**31 <= start <= start + n - 1 < 2**31:
                raise ValueError("Discrete observation range exceeds int32")
            return cls("discrete", dtype="int32", n=n, start=start)
        if isinstance(space, gym.spaces.Dict):
            if not space.spaces or not all(isinstance(k, str) for k in space.spaces):
                raise ValueError("expected a nonempty Dict with string keys")
            keys = tuple(sorted(space.spaces))
            return cls("dict", keys=keys, children=tuple(cls.from_space(space.spaces[k]) for k in keys))
        if isinstance(space, gym.spaces.Tuple) and space.spaces:
            return cls("tuple", children=tuple(cls.from_space(child) for child in space.spaces))
        raise ValueError(f"unsupported observation space: {type(space).__name__}; expected Box or Discrete leaves")

    @classmethod
    def from_dict(cls, data):
        return cls(data["kind"], tuple(data["shape"]), data["dtype"],
                   None if data["low"] is None else tuple(data["low"]),
                   None if data["high"] is None else tuple(data["high"]),
                   tuple(data["keys"]), tuple(cls.from_dict(child) for child in data["children"]),
                   data.get("n", 0), data.get("start", 0))

    def map(self, leaf):
        if self.kind in ("box", "discrete"):
            return leaf(self)
        children = tuple(child.map(leaf) for child in self.children)
        if self.kind == "tuple":
            return children
        if self.kind == "dict":
            return dict(zip(self.keys, children, strict=True))
        raise ValueError(f"invalid observation kind: {self.kind}")

    def storage_spec(self):
        return self.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, np.dtype(leaf.dtype)))

    def prepare(self, observation):
        """Convert Gym category scalars, without changing any Box dtype."""
        if self.kind == "box":
            return observation
        if self.kind == "discrete":
            value = np.asarray(observation)
            if (value.shape != () or value.dtype.kind not in "iu"
                    or not self.start <= int(value) < self.start + self.n):
                raise ValueError("invalid Discrete observation")
            return np.asarray(value, dtype=np.int32)
        if self.kind == "dict":
            if not isinstance(observation, dict) or set(observation) != set(self.keys):
                raise ValueError("observation Dict keys mismatch")
            return {key: child.prepare(observation[key])
                    for key, child in zip(self.keys, self.children, strict=True)}
        if self.kind == "tuple":
            if not isinstance(observation, tuple) or len(observation) != len(self.children):
                raise ValueError("observation Tuple mismatch")
            return tuple(child.prepare(value)
                         for child, value in zip(self.children, observation, strict=True))
        raise ValueError(f"invalid observation kind: {self.kind}")

    @property
    def has_discrete(self):
        return self.kind == "discrete" or any(child.has_discrete for child in self.children)

    def space(self):
        if self.kind == "box":
            return _box(self.shape, self.dtype, self.low, self.high)
        if self.kind == "discrete":
            return gym.spaces.Discrete(self.n, start=self.start)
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


def _file_reference(module):
    if not module.endswith(".py"):
        return module, None
    path = Path(module).expanduser().resolve(strict=True)
    return str(path), sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=32)
def _load_file(path, digest, source):
    # Use the verified bytes, not a potentially stale .pyc. A deterministic
    # module identity also supports dataclasses and type annotations.
    name = "_zoorkhaneh_model_" + sha256((path + digest).encode()).hexdigest()
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source, path, "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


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
    source_sha256: str | None = None

    @classmethod
    def from_space(cls, module: str, space: gym.Space, num_actions: int) -> "ModelSpec":
        module, digest = _file_reference(module)
        tree = ObservationTree.from_space(space)
        if tree.kind == "box":
            return cls(module, tree.shape, num_actions, tree.dtype, tree.low, tree.high,
                       source_sha256=digest)
        return cls(module, None, num_actions, obs_tree=tree, source_sha256=digest)

    @classmethod
    def from_dict(cls, spec: dict) -> "ModelSpec":
        return cls(
            spec["module"], None if spec["obs_shape"] is None else tuple(spec["obs_shape"]), spec["num_actions"],
            spec.get("obs_dtype", "float32"),
            None if spec.get("obs_low") is None else tuple(spec["obs_low"]),
            None if spec.get("obs_high") is None else tuple(spec["obs_high"]),
            None if spec.get("obs_tree") is None else ObservationTree.from_dict(spec["obs_tree"]),
            spec.get("source_sha256"),
        )

    def observation_space(self) -> gym.Space:
        if self.obs_tree is not None:
            return self.obs_tree.space()
        return _box(self.obs_shape, self.obs_dtype, self.obs_low, self.obs_high)

    def storage_spec(self):
        if self.obs_tree is not None:
            return self.obs_tree.storage_spec()
        return jax.ShapeDtypeStruct(self.obs_shape, np.dtype(self.obs_dtype))

    def prepare_observation(self, observation):
        if self.obs_tree is not None:
            return self.obs_tree.prepare(observation)
        return observation

    def verify_source(self):
        """Recheck direct files even when the parameter layout is cached."""
        if self.source_sha256 is None:
            if self.module.endswith(".py"):
                raise ValueError("direct model file requires a source hash")
            return None
        try:
            source = Path(self.module).read_bytes()
        except OSError as exc:
            raise ValueError(f"model source unavailable: {self.module}") from exc
        if sha256(source).hexdigest() != self.source_sha256:
            raise ValueError(f"model source hash mismatch: {self.module}; restart with a fresh model or restore the original source")
        return source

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
            and self.source_sha256 == other.source_sha256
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
        source = self.verify_source()
        module = (import_module(self.module) if source is None else
                  _load_file(self.module, self.source_sha256, source))
        policy = module.make_policy(observation_space, self.num_actions)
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

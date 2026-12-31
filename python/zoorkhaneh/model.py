"""Resolve an experiment's Python model definition."""

import json
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Literal

import gymnasium as gym
import jax
import numpy as np
from pydantic import PositiveInt, TypeAdapter

from .algorithms.aim import AIMPolicy
from .config import CONFIG


# TODO: Ok but couldn't we have just pickled the space itself?
@dataclass(frozen=True)
class ObservationTree:
    """Immutable Gym space metadata; the learner only receives its layout."""

    __pydantic_config__ = CONFIG
    kind: Literal["box", "dict", "tuple", "discrete"]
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
    def bound(values):
        if values is None:
            raise ValueError("missing Box bounds")
        if len(values) == 1:
            return np.asarray(values[0], dtype=dtype).item()
        return np.asarray(values, dtype=dtype).reshape(shape)
    return gym.spaces.Box(low=bound(low), high=bound(high),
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
    if spec is None:
        raise ImportError(f"cannot create a module spec for {path}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source, path, "exec"), module.__dict__)  # noqa: S102 - trusted model, verified bytes
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@dataclass(frozen=True)
class ModelSpec:
    __pydantic_config__ = CONFIG
    module: str
    obs_tree: ObservationTree
    num_actions: PositiveInt
    source_sha256: str | None = None
    context_size: PositiveInt = 1

    @classmethod
    def from_space(cls, module: str, space: gym.Space, num_actions: int, *, context_size: int = 1) -> "ModelSpec":
        module, digest = _file_reference(module)
        return cls(module, ObservationTree.from_space(space), num_actions, digest, context_size)

    @classmethod
    def from_dict(cls, spec: dict) -> "ModelSpec":
        return TypeAdapter(cls).validate_json(json.dumps(spec, allow_nan=False))

    def observation_space(self) -> gym.Space:
        space = self.obs_tree.space()
        if ObservationTree.from_space(space) != self.obs_tree:
            raise ValueError("invalid observation metadata")
        return space

    def storage_spec(self):
        return self.obs_tree.storage_spec()

    def prepare_observation(self, observation):
        return self.obs_tree.prepare(observation)

    def verify_source(self):
        """Recheck direct files even when the parameter layout is cached."""
        if not self.module or self.module.endswith(".py") != (self.source_sha256 is not None):
            raise ValueError("invalid model reference or missing source hash")
        if self.source_sha256 is None:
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
                or self != ModelSpec.from_space(
                    self.module, env.observation_space, int(env.action_space.n), context_size=self.context_size)):
            raise ValueError("environment and policy spaces do not match")

    def build(self, key: jax.Array, observation_space: gym.Space | None = None, *, p: float) -> AIMPolicy:
        if observation_space is None:
            observation_space = self.observation_space()
        elif ObservationTree.from_space(observation_space) != self.obs_tree:
            raise ValueError("observation space does not match model specification")
        source = self.verify_source()
        module = (import_module(self.module) if source is None else
                  _load_file(self.module, self.source_sha256, source))
        policy = module.make_policy(key, observation_space, self.num_actions, p=p, context_size=self.context_size)
        if not isinstance(policy, AIMPolicy):
            raise TypeError("make_policy must return an AIMPolicy")
        if policy.p != p:
            raise ValueError(f"model returned p={policy.p}, expected {p}")
        if policy.evidence.action.shape != (self.context_size,):
            raise ValueError("model returned the wrong context size")
        latent = jax.eval_shape(policy.initial_latent, key)
        values, successor = jax.eval_shape(policy.action_values, self.storage_spec(), latent)
        if jax.tree.structure(latent) != jax.tree.structure(successor) or not all(
            x.shape == y.shape and x.dtype == y.dtype
            for x, y in zip(jax.tree.leaves(latent), jax.tree.leaves(successor), strict=True)
        ):
            raise TypeError("action_values must preserve the latent pytree, shapes and dtypes")
        if not isinstance(values, jax.ShapeDtypeStruct):
            raise TypeError("model must return an array of action values")
        if values.shape != (self.num_actions,):
            raise ValueError(f"expected one value per action, got {values.shape} for {self.num_actions} actions")
        return policy


def actor_environment(actor_env, override):
    if override is not None and override != actor_env:
        warnings.warn(f"overriding actor environment {actor_env!r} with {override!r}", stacklevel=2)
    return actor_env if override is None else override

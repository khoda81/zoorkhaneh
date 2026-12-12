"""Atomic inference snapshots with explicit model module identity."""

import io
import json
import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, NamedTuple

import gymnasium as gym
import jax
import numpy as np

from .collectors import gymnasium as collector
from .model import ModelSpec, legacy_module


class ActorFile(NamedTuple):
    env: str
    model: ModelSpec
    snapshot: collector.ActorSnapshot


def _write(file: BinaryIO, env: str, model: ModelSpec, snapshot: collector.ActorSnapshot) -> None:
    metadata = {"format": 5, "env": env, "model": asdict(model),
                "version": snapshot.version, "gamma": snapshot.gamma}
    arrays = [np.asarray(x) for x in jax.tree.leaves(snapshot.actor)]
    np.savez(file, *arrays, metadata=np.asarray(json.dumps(metadata)))


def dumps(env: str, model: ModelSpec, snapshot: collector.ActorSnapshot) -> bytes:
    file = io.BytesIO()
    _write(file, env, model, snapshot)
    return file.getvalue()


def save(path: str | Path, env: str, model: ModelSpec, snapshot: collector.ActorSnapshot) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            tmp = Path(file.name)
            _write(file, env, model, snapshot)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


@lru_cache(maxsize=16)
def _layout(model: ModelSpec, cpu: jax.Device):
    # Reloading a snapshot need not execute random network initialization.
    with jax.default_device(cpu):
        abstract = jax.eval_shape(model.build().init, jax.random.key(0))
    return jax.tree.flatten(abstract)


def load(
    path: str | Path | BinaryIO, cpu: jax.Device, *,
    observation_space: gym.Space | None = None, legacy_gamma: float | None = None,
) -> ActorFile:
    """Only load trusted files: model module names refer to executable Python."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        spec = metadata["model"]
        if metadata["format"] == 1:
            model = ModelSpec(legacy_module(spec), (spec["obs_dim"],), spec["action_dim"])
        elif metadata["format"] in (2, 3, 4, 5):
            model = ModelSpec.from_dict(spec)
        else:
            raise ValueError("unsupported actor snapshot format")
        gamma = metadata.get("gamma", legacy_gamma)
        if gamma is None:
            raise ValueError("older actor snapshot needs its training discount (--gamma)")
        if observation_space is not None and model.obs_tree is None and model.obs_low is None:
            if not isinstance(observation_space, gym.spaces.Box) or model.obs_shape != observation_space.shape:
                raise ValueError("legacy actor observation shape mismatch")
            model = ModelSpec.from_space(model.module, observation_space, model.num_actions)
        model.verify_source()
        leaves, tree = _layout(model, cpu)
        if len(archive.files) != len(leaves) + 1:
            raise ValueError("actor snapshot parameter count mismatch")
        restored = []
        for i, template in enumerate(leaves):
            value = archive[f"arr_{i}"]
            if value.shape != template.shape or value.dtype != template.dtype:
                raise ValueError(f"actor snapshot parameter mismatch: arr_{i}")
            restored.append(jax.device_put(value, cpu))
        actor = tree.unflatten(restored)
    return ActorFile(metadata["env"], model, collector.ActorSnapshot(metadata["version"], actor, gamma))


def loads(data: bytes, cpu: jax.Device, *, legacy_gamma: float | None = None) -> ActorFile:
    """Load a trusted in-memory snapshot; model modules are executable code."""
    return load(io.BytesIO(data), cpu, legacy_gamma=legacy_gamma)


def download(url: str, cpu: jax.Device, *, legacy_gamma: float | None = None) -> ActorFile:
    """Fetch an inference snapshot from a trusted trainer without local files."""
    from urllib.request import urlopen

    limit = 128 * 1024 * 1024
    with urlopen(url, timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("policy snapshot exceeds 128 MiB")
    return loads(data, cpu, legacy_gamma=legacy_gamma)

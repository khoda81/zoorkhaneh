"""Atomic inference snapshots with explicit model module identity."""

import json
import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import jax
import numpy as np

from . import collector
from .model import ModelSpec, legacy_module


class ActorFile(NamedTuple):
    env: str
    model: ModelSpec
    snapshot: collector.ActorSnapshot


def save(path: str | Path, env: str, model: ModelSpec, snapshot: collector.ActorSnapshot) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(format=2, env=env, model=asdict(model), version=snapshot.version)
    arrays = [np.asarray(x) for x in jax.tree.leaves(snapshot.actor)]
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            tmp = Path(file.name)
            np.savez(file, *arrays, metadata=np.asarray(json.dumps(metadata)))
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


def load(path: str | Path, cpu: jax.Device) -> ActorFile:
    """Only load trusted files: model module names refer to executable Python."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        spec = metadata["model"]
        if metadata["format"] == 1:
            model = ModelSpec(legacy_module(spec), (spec["obs_dim"],), spec["action_dim"])
        elif metadata["format"] == 2:
            model = ModelSpec(spec["module"], tuple(spec["obs_shape"]), spec["num_actions"])
        else:
            raise ValueError("unsupported actor snapshot format")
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
    return ActorFile(metadata["env"], model, collector.ActorSnapshot(metadata["version"], actor))

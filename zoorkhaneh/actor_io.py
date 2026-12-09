"""Atomic, portable actor-only snapshots; no optimizer or replay state."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import jax
import numpy as np

from . import collector, networks, rmrl


class ActorFile(NamedTuple):
    env: str
    model: rmrl.Model
    snapshot: collector.ActorSnapshot


def save(
    path: str | Path,
    env: str,
    model: rmrl.Model,
    snapshot: collector.ActorSnapshot,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    layout = [(len(net.affine), len(net.norm)) for net in snapshot.actor]
    metadata = dict(
        format=1, env=env, model=asdict(model), version=snapshot.version, layout=layout
    )
    arrays = [np.asarray(x) for x in jax.tree.leaves(snapshot.actor)]
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            tmp = Path(file.name)
            np.savez(file, metadata=np.asarray(json.dumps(metadata)), *arrays)
        # Readers see either the complete previous file or the complete new one.
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def load(path: str | Path, cpu: jax.Device) -> ActorFile:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata["format"] != 1:
            raise ValueError("unsupported actor snapshot format")
        spec = metadata["model"]
        spec["hidden"] = tuple(spec["hidden"])
        model = rmrl.Model(**spec)
        index = 0

        def pairs(count: int):
            nonlocal index
            result = []
            for _ in range(count):
                result.append(
                    tuple(jax.device_put(archive[f"arr_{index + j}"], cpu) for j in range(2))
                )
                index += 2
            return tuple(result)

        actor = tuple(
            networks.Weights(pairs(affine), pairs(norm))
            for affine, norm in metadata["layout"]
        )
    return ActorFile(
        metadata["env"], model, collector.ActorSnapshot(metadata["version"], actor)
    )

"""Portable inference snapshots. Only load trusted model references."""

import io
from functools import lru_cache
from typing import Literal, NamedTuple

import jax
from pydantic import NonNegativeInt

from . import archive
from .algorithms.bellman import BellmanPolicy
from .algorithms.discrete import DiscretePolicy
from .collectors.gymnasium import ActorSnapshot
from .config import Probability
from .model import ModelSpec, actor_environment


class ActorFile(NamedTuple):
    env: str
    model: ModelSpec
    snapshot: ActorSnapshot[DiscretePolicy | BellmanPolicy]

    def validate_refresh(self, new: "ActorFile", env_override: str | None) -> None:
        """Compiled inference can adopt new weights only for the same policy."""
        if new.model != self.model:
            raise ValueError("policy architecture changed, restart required")
        if new.snapshot.actor.p != self.snapshot.actor.p:
            raise ValueError("policy discount changed, restart required")
        if new.env != self.env:
            if env_override is None:
                raise ValueError("policy environment changed, restart required")
            actor_environment(new.env, env_override)


class PolicyMetadata(archive.Metadata):
    kind: Literal["policy"] = "policy"
    env: str
    model: ModelSpec
    version: NonNegativeInt
    p: Probability


def _metadata(env, model, snapshot):
    return PolicyMetadata(
        env=env, model=model, version=snapshot.version, p=snapshot.actor.p
    )


def dumps(env: str, model: ModelSpec, snapshot: ActorSnapshot[DiscretePolicy | BellmanPolicy]) -> bytes:
    file = io.BytesIO()
    archive.write(file, _metadata(env, model, snapshot), policy=snapshot.actor)
    return file.getvalue()


def save(path, env: str, model: ModelSpec, snapshot: ActorSnapshot[DiscretePolicy | BellmanPolicy]) -> None:
    archive.save(path, _metadata(env, model, snapshot), policy=snapshot.actor)


@lru_cache(maxsize=16)
def _layout(model: ModelSpec, p: float, cpu: jax.Device):
    # Reloading a snapshot need not execute random network initialization.
    with jax.default_device(cpu):
        return jax.eval_shape(lambda key: model.build(key, p=p), jax.random.key(0))


def load(path, cpu: jax.Device) -> ActorFile:
    """Only load trusted files. Model module names identify executable Python."""

    def templates(metadata):
        metadata.model.verify_source()
        return {"policy": _layout(metadata.model, metadata.p, cpu)}

    meta, arrays = archive.read(path, PolicyMetadata, templates, cpu)
    return ActorFile(
        meta.env, meta.model, ActorSnapshot(meta.version, arrays["policy"])
    )


def loads(data: bytes, cpu: jax.Device) -> ActorFile:
    return load(io.BytesIO(data), cpu)


def download(url: str, cpu: jax.Device) -> ActorFile:
    """Fetch an inference snapshot from a trusted trainer without local files."""
    from urllib.request import urlopen

    limit = 128 * 1024 * 1024
    with urlopen(url, timeout=30) as response:
        data = response.read(limit + 1)
    if limit < len(data):
        raise ValueError("policy snapshot exceeds 128 MiB")
    return loads(data, cpu)

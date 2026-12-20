"""Portable replay exports and complete, single-boundary learner checkpoints."""

from typing import Literal

import jax
import numpy as np
from pydantic import Field, NonNegativeInt, PositiveInt

from . import archive
from .config import Capacity, PositiveFinite, Probability
from .engine import replay
from .engine.replay_runtime import HeadReplay
from .engine.trainer import Policy, Trainer
from .model import ModelSpec, ObservationTree
from .observation import ObservationCodec


class _ReplayState(archive.Metadata):
    # Existing initialized archives omit this field. Only unallocated replay
    # needs an explicit marker and has no device-array payload.
    replay_initialized: bool = Field(default=True, exclude_if=bool)


class ReplayMetadata(_ReplayState):
    kind: Literal["replay"] = "replay"
    env: str
    observation: ObservationTree
    actions: PositiveInt
    capacity: Capacity
    rng: dict


class CheckpointMetadata(_ReplayState):
    kind: Literal["checkpoint"] = "checkpoint"
    env: str
    model: ModelSpec
    version: NonNegativeInt
    gamma: Probability
    batch_size: PositiveInt
    temporal_size: PositiveInt
    optimizer: Literal["adam", "sgd"]
    lr: PositiveFinite
    key_impl: str
    capacity: Capacity
    rng: dict


def _memory_layout(spec, capacity):
    observation = spec.storage_spec()
    ObservationCodec(observation).header(spec.num_actions)
    return jax.eval_shape(lambda: replay.flat_init(capacity, observation, (), np.int32))


def _restore_memory(memory, meta, config, spec, device):
    if memory is None:
        return HeadReplay.empty(meta.capacity, spec.storage_spec(), (), np.int32,
                                seed=config.seed, device=device, mutable=config.mutable_replay,
                                rng_state=meta.rng)
    edges = np.asarray(memory.edge)
    if not np.isin(edges, [replay.EMPTY, replay.TERMINAL, replay.LINKED]).all():
        raise ValueError("invalid replay topology")
    act = np.asarray(memory.storage.act)
    if not ((0 <= act) & (act < spec.num_actions)).all():
        raise ValueError("invalid replay action")
    if not np.isfinite(np.asarray(memory.storage.reward)).all():
        raise ValueError("invalid replay reward")
    return HeadReplay(
        memory, seed=config.seed, mutable=config.mutable_replay, rng_state=meta.rng
    )


def save_replay(path, trainer, env):
    spec = trainer.policy.spec
    memory, rng = trainer.replay.export()
    meta = ReplayMetadata(
        env=env,
        observation=spec.obs_tree,
        actions=spec.num_actions,
        capacity=trainer.replay.capacity,
        rng=rng,
        replay_initialized=memory is not None,
    )
    archive.save(path, meta, replay=memory)


def load_replay(path, env, spec, config, device):
    def templates(meta):
        if (
            meta.env != env
            or meta.observation != spec.obs_tree
            or meta.actions != spec.num_actions
            or meta.capacity != config.capacity
        ):
            raise ValueError("replay environment, spaces or capacity mismatch")
        return {"replay": _memory_layout(spec, meta.capacity) if meta.replay_initialized else None}

    meta, groups = archive.read(path, ReplayMetadata, templates, device)
    return _restore_memory(groups["replay"], meta, config, spec, device)


def save(path, trainer, env, config):
    """Call on the trainer owner thread. Pending uploads belong to this boundary."""
    state = jax.block_until_ready(trainer.state)
    memory, rng = trainer.replay.export()
    meta = CheckpointMetadata(
        env=env,
        model=trainer.policy.spec,
        version=trainer.updates,
        gamma=trainer.policy.definition.gamma,
        optimizer=config.optimizer,
        lr=config.lr,
        batch_size=trainer.batch_size,
        temporal_size=trainer.temporal_size,
        key_impl=str(jax.random.key_impl(state.key)),
        capacity=trainer.replay.capacity,
        rng=rng,
        replay_initialized=memory is not None,
    )
    archive.save(
        path,
        meta,
        policy=state.params,
        optimizer=state.optimizer,
        key=jax.random.key_data(state.key),
        replay=memory,
    )


def load(path, config, optimizer, device):
    """Validate all components before constructing a new learner. No live stream survives restart."""

    def templates(meta):
        for name in (
            "capacity",
            "optimizer",
            "lr",
            "batch_size",
            "temporal_size",
            "gamma",
        ):
            if getattr(config, name) != getattr(meta, name):
                raise ValueError(f"checkpoint {name} mismatch")
        key = jax.random.key(0)
        if str(jax.random.key_impl(key)) != meta.key_impl:
            raise ValueError("checkpoint PRNG implementation mismatch")
        params = jax.eval_shape(meta.model.build(gamma=meta.gamma).init, key)
        return {
            "policy": params,
            "optimizer": jax.eval_shape(optimizer.init, params),
            "key": jax.random.key_data(key),
            "replay": _memory_layout(meta.model, meta.capacity) if meta.replay_initialized else None,
        }

    with jax.default_device(device):
        meta, groups = archive.read(path, CheckpointMetadata, templates, device)
        memory = _restore_memory(groups["replay"], meta, config, meta.model, device)
        policy = Policy(meta.model, meta.model.build(gamma=meta.gamma), groups["policy"])
        trainer = Trainer(
            policy,
            optimizer,
            groups["optimizer"],
            memory,
            jax.random.wrap_key_data(groups["key"]),
            batch_size=meta.batch_size,
            temporal_size=meta.temporal_size,
            updates=meta.version,
        )
    return trainer, meta.env

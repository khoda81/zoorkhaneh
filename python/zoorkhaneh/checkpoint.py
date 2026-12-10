"""Versioned, atomic, non-pickle learner and replay checkpoints."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
import numpy as np

from .config import TrainConfig
from .engine import learner, replay
from .model import legacy_module


@dataclass(frozen=True)
class Counters:
    env_steps: int = 0
    updates: int = 0
    terminated: int = 0
    truncated: int = 0
    preloaded: int = 0
    wall_time_s: float = 0.0


# These settings define the learner, environment and replay layout. Runtime
# scheduling, logging, target budgets and backend may change on resume.
COMPATIBLE = (
    "env", "envs", "lane_capacity", "model", "optimizer", "lr", "gamma",
)


def _metadata(archive) -> dict:
    meta = json.loads(archive["metadata"].item())
    if meta["format"] not in (1, 2, 3):
        raise ValueError("unsupported checkpoint format")
    return meta


def metadata(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return _metadata(archive)


def saved_config(meta: dict) -> dict:
    config = dict(meta["config"])
    # Versions 1–3 originally recorded total capacity. The storage layout
    # is unchanged by the configuration rename.
    if "capacity" in config:
        total = config.pop("capacity")
        lanes = config["envs"]
        if lanes <= 0 or total % lanes:
            raise ValueError("invalid legacy checkpoint replay capacity")
        lane_capacity = total // lanes
        if config.get("lane_capacity", lane_capacity) != lane_capacity:
            raise ValueError("conflicting checkpoint capacity settings")
        config["lane_capacity"] = lane_capacity
    if meta["format"] == 1:
        if config.get("detach_value"):
            raise ValueError("legacy semi-gradient checkpoints require latent-q")
        config["model"] = legacy_module(config)
        for key in ("architecture", "hidden", "initializer", "feature_dim", "critic",
                    "latent_dim", "policy", "policy_bins", "mode", "regret_gap", "detach_value"):
            config.pop(key, None)
    # Old behavior-policy warmup/exploration settings are no longer used.
    config.pop("warmup", None)
    config.pop("epsilon", None)
    config["load_replay"] = tuple(config["load_replay"])
    return config


def validate(meta: dict, args: TrainConfig) -> Counters:
    old = saved_config(meta)
    incompatible = [name for name in COMPATIBLE if old[name] != getattr(args, name)]
    if (old["offline_updates"] is None) != (args.offline_updates is None):
        incompatible.append("offline_updates (training mode)")
    if incompatible:
        raise ValueError("checkpoint configuration mismatch: " + ", ".join(incompatible))
    counters = Counters(**meta["counters"])
    if args.offline_updates is not None:
        if args.offline_updates <= counters.updates:
            raise ValueError("--offline-updates must exceed checkpoint updates")
    else:
        assert args.steps is not None
        if args.steps <= counters.env_steps:
            raise ValueError("--steps must exceed checkpoint environment steps")
    return counters


def save(
    path: str | Path,
    args: TrainConfig,
    state: learner.State,
    memory: replay.Memory,
    counters: Counters,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(memory.index.edge, jax.Ref):
        memory = replay.snapshot_refs(memory)
    meta = {
        "format": 3, "config": asdict(args), "counters": asdict(counters),
        "key_impl": str(jax.random.key_impl(state.key)),
    }
    leaves = jax.tree.leaves((state.params, state.optimizer))
    arrays = {f"state_{i}": np.asarray(x) for i, x in enumerate(leaves)}
    arrays.update({f"replay_{i}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(memory))})
    arrays["key"] = np.asarray(jax.random.key_data(state.key))
    arrays["metadata"] = np.asarray(json.dumps(meta))
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            tmp = Path(file.name)
            np.savez(file, **arrays)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def restore(
    path: str | Path,
    args: TrainConfig,
    template: learner.State,
    obs_dim: int,
    action_shape: tuple[int, ...],
    action_dtype,
    device: jax.Device,
) -> tuple[learner.State, replay.Replay, Counters]:
    with np.load(path, allow_pickle=False) as archive:
        meta = _metadata(archive)
        counters = validate(meta, args)

        def array(name, shape, dtype):
            value = archive[name]
            if value.shape != shape or value.dtype != np.dtype(dtype):
                raise ValueError(f"checkpoint array mismatch: {name}")
            return jax.device_put(value, device)

        leaves, tree = jax.tree.flatten((template.params, template.optimizer))
        if sum(name.startswith("state_") for name in archive.files) != len(leaves):
            raise ValueError("checkpoint state parameter count mismatch")
        params, optimizer = tree.unflatten([
            array(f"state_{i}", x.shape, x.dtype) for i, x in enumerate(leaves)
        ])
        key = jax.random.wrap_key_data(
            jax.device_put(archive["key"], device), impl=meta["key_impl"]
        )
        if meta["format"] == 3:
            shape = (args.lane_capacity * args.envs,)
            specs = (
                (shape, np.uint8), ((), np.int32), ((), np.int32),
                ((), np.int32), ((), np.int32),
                ((*shape, obs_dim), np.float32), ((*shape, *action_shape), action_dtype),
                (shape, np.float32),
            )
            values = [array(f"replay_{i}", s, d) for i, (s, d) in enumerate(specs)]
            memory = replay.Replay(replay.Index(*values[:5]), replay.Storage(*values[5:]))
            if int(memory.index.lanes) != args.envs:
                raise ValueError("checkpoint replay lane count does not match configuration")
        else:
            # Old time-major rings had independent head positions. Rotate
            # each lane to end at its live node, then flatten lane-major.
            # All valid edges and their exact stored cumulative rewards survive.
            shape = (args.lane_capacity, args.envs)
            specs = (
                (shape, np.uint8), ((args.envs,), np.int32),
                ((), np.int32), ((), np.int32),
                ((*shape, obs_dim), np.float32), ((*shape, *action_shape), action_dtype),
                (shape, np.float32),
            )
            edge, head, extent, size, obs, act, reward = [
                array(f"replay_{i}", s, d) for i, (s, d) in enumerate(specs)
            ]
            del extent
            spacing = shape[0]
            rows = (np.asarray(head)[:, None] + np.arange(spacing)) % spacing
            lanes = np.arange(args.envs)[:, None]
            def flatten(x):
                host = np.asarray(x)
                return host[rows, lanes].reshape((args.lane_capacity * args.envs, *host.shape[2:]))
            memory = jax.device_put(replay.Replay(
                replay.Index(flatten(edge), np.int32(spacing - 1), np.int32(spacing),
                             np.int32(args.envs), np.asarray(size)),
                replay.Storage(flatten(obs), flatten(act), flatten(reward)),
            ), device)
    return learner.State(params, optimizer, key), memory, counters

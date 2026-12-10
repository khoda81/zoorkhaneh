"""Portable transition archives. No device, ring shape or pickle on disk."""

from os import PathLike

import jax
import numpy as np
from jax.typing import ArrayLike

from .engine import replay


def _validate(batch: replay.Batch[ArrayLike]) -> replay.Batch[np.ndarray]:
    obs, act, reward, bootstrap, next_obs = map(np.asarray, batch)
    if reward.ndim != 1:
        raise ValueError(f"reward: expected a 1D array, got shape {reward.shape}")
    n = len(reward)
    if n == 0:
        raise ValueError("reward: replay archive contains no transitions")
    if obs.ndim != 2:
        raise ValueError(f"obs: expected a 2D array, got shape {obs.shape}")
    if next_obs.shape != obs.shape:
        raise ValueError(f"next_obs: expected shape {obs.shape}, got {next_obs.shape}")
    if obs.shape[0] != n:
        raise ValueError(f"obs: expected {n} transitions, got {obs.shape[0]}")
    if act.ndim not in (1, 2):
        raise ValueError(f"act: expected a 1D or 2D array, got shape {act.shape}")
    if act.shape[0] != n:
        raise ValueError(f"act: expected {n} transitions, got {act.shape[0]}")
    if bootstrap.shape != (n,):
        raise ValueError(f"bootstrap: expected shape {(n,)}, got {bootstrap.shape}")
    action_dtype = np.int32 if act.ndim == 1 else np.float32
    for name, array, dtype in (
        ("obs", obs, np.float32),
        ("next_obs", next_obs, np.float32),
        ("reward", reward, np.float32),
        ("bootstrap", bootstrap, np.bool_),
        ("act", act, action_dtype),
    ):
        if array.dtype != dtype:
            raise ValueError(f"{name}: expected dtype {np.dtype(dtype)}, got {array.dtype}")
    for name, array in (("obs", obs), ("act", act), ("reward", reward), ("next_obs", next_obs)):
        nonfinite = ~np.isfinite(array)
        if nonfinite.any():
            index = np.unravel_index(nonfinite.argmax(), array.shape)
            raise ValueError(f"{name}: nonfinite value {array[index]} at index {tuple(map(int, index))}")
    if act.ndim == 2 and np.any(1 < np.abs(act)):
        raise ValueError(f"continuous actions must be normalized to [-1, 1]; got range [{act.min()}, {act.max()}]")
    return replay.Batch(obs, act, reward, bootstrap, next_obs)


def save(
    path: str | PathLike[str], batch: replay.Batch[ArrayLike], env_id: str
) -> None:
    """Save only real transitions, in normalized learner action coordinates."""
    batch = _validate(batch)
    with open(path, "wb") as file:
        np.savez_compressed(
            file, version=np.int32(1), env_id=np.asarray(env_id), **batch._asdict()
        )


def load(path: str | PathLike[str], env_id: str) -> replay.Batch[np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        version = data["version"].item()
        if version != 1:
            raise ValueError(f"incompatible replay archive {path}: expected version 1, got {version}")
        actual_env = data["env_id"].item()
        if actual_env != env_id:
            raise ValueError(f"incompatible replay archive {path}: expected environment {env_id!r}, got {actual_env!r}")
        try:
            return _validate(replay.Batch(*(data[k] for k in replay.Batch._fields)))
        except (ValueError, KeyError) as exc:
            raise ValueError(f"replay archive {path}: {exc}") from exc


def export(memory: replay.Replay | replay.FlatReplay) -> replay.Batch[np.ndarray]:
    """Export valid edges (physical order for flat replay, lane order for legacy).

    Terminal successors are intentionally absent in the ring; export zero
    placeholders (the archive's bootstrap flag declares them irrelevant).
    """
    i, s = jax.device_get(memory)
    if isinstance(memory, replay.FlatReplay):
        edge = i
        capacity = len(edge)
        src = np.flatnonzero(edge & replay.LINK_BIT)
    else:
        edge = i.edge
        capacity = len(edge)
        lanes = int(i.lanes)
        spacing = capacity // lanes
        positions = (
            int(i.cursor) - spacing + 1 + np.arange(lanes, dtype=np.int64)[:, None] * spacing
            + np.arange(spacing)
        ) % capacity
        src = positions[(edge[positions] & replay.LINK_BIT) != 0]
    dst = (src + 1) % capacity
    bootstrap = (edge[src] & replay.BOOTSTRAP_BIT) != 0
    next_obs = np.where(bootstrap.reshape((-1,) + (1,) * (s.obs.ndim - 1)), s.obs[dst], 0.0)
    return replay.Batch(
        s.obs[src], s.act[src], s.reward[dst] - s.reward[src],
        bootstrap, next_obs,
    )


def seed(
    initial_obs: ArrayLike,
    lane_capacity: int,
    batch: replay.Batch[ArrayLike],
    *,
    action_dim: int,
    discrete: bool,
    device: jax.Device,
) -> replay.Replay:
    """Pack archived edges, aligning all live heads at one common cursor.

    Terminal successors share the next source/reset node. Bootstrapping
    discontinuities require an endpoint followed by an invalid edge.
    """
    obs, act, reward, bootstrap, next_obs = _validate(batch)
    initial_obs = np.asarray(initial_obs, np.float32)
    lanes = len(initial_obs)
    assert 0 < lanes
    assert 2 <= lane_capacity, "each lane needs distinct source and successor nodes"
    capacity = lanes * lane_capacity
    assert capacity < 2**31, "ring indices use signed int32"
    if obs.shape[1:] != initial_obs.shape[1:]:
        raise ValueError(f"obs: expected observation shape {initial_obs.shape[1:]}, got {obs.shape[1:]}")
    action_shape = () if discrete else (action_dim,)
    if act.shape[1:] != action_shape:
        raise ValueError(f"act: expected action shape {action_shape}, got {act.shape[1:]}")
    if discrete and (np.any(act < 0) or np.any(action_dim <= act)):
        raise ValueError(f"act: expected indices in [0, {action_dim}), got range [{act.min()}, {act.max()}]")
    spacing = lane_capacity
    edge = np.zeros(capacity, np.uint8)
    storage = replay.Storage(
        np.zeros((capacity, *obs.shape[1:]), np.float32),
        np.zeros((capacity, *act.shape[1:]), act.dtype),
        np.zeros(capacity, np.float32),
    )
    segments = []
    cursor = 0
    for lane, indices in enumerate(np.array_split(np.arange(len(reward)), lanes)):
        gaps = np.zeros(len(indices), bool)
        if len(indices):
            gaps[1:] = (
                bootstrap[indices[:-1]]
                & np.any(next_obs[indices[:-1]] != obs[indices[1:]], axis=1)
            )
            positions = np.arange(len(indices)) + np.cumsum(gaps)
            end = int(positions[-1]) + 1 + int(bootstrap[indices[-1]])
        else:
            positions = np.empty(0, np.int64)
            end = 0
        if spacing <= end:
            raise ValueError(
                f"replay archive does not fit in lane {lane}: "
                f"needs at least {end + 1} nodes, has {spacing}; increase --lane-capacity"
            )
        cursor = max(cursor, end)
        segments.append((indices, gaps, positions, end))

    for lane, (indices, gaps, positions, end) in enumerate(segments):
        base = lane * spacing
        live = base + cursor
        storage.obs[live] = initial_obs[lane]
        if not len(indices):
            continue
        src = base + cursor - end + positions
        storage.obs[src] = obs[indices]
        storage.act[src] = act[indices]
        edge[src] = np.where(bootstrap[indices], replay.LINKED, replay.TERMINAL)
        # Rebase at invalid edges. Terminal edges must retain the reward
        # prefix even if the successor observation belongs to a reset.
        for chain in np.split(np.arange(len(indices)), np.flatnonzero(gaps)):
            prefix = np.concatenate(([0.0], np.cumsum(reward[indices[chain]], dtype=np.float64)))
            storage.reward[src[chain]] = prefix[:-1]
            storage.reward[src[chain] + 1] = prefix[1:]
        endpoints = np.concatenate((gaps[1:], bootstrap[indices[-1:]]))
        storage.obs[src[endpoints] + 1] = next_obs[indices[endpoints]]
    index = replay.Index(edge, np.int32(cursor), np.int32(cursor + 1),
                         np.int32(lanes), np.int32(len(reward)))
    return jax.device_put(replay.Replay(index, storage), device)

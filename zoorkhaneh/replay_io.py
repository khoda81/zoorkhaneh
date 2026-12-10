"""Portable transition archives. No device, ring shape or pickle on disk."""

from os import PathLike

import jax
import numpy as np
from jax.typing import ArrayLike

from . import replay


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


def export(memory: replay.Replay) -> replay.Batch[np.ndarray]:
    """Export every valid edge once, in chronological order within each lane."""
    i, s = jax.device_get(memory)
    n, lanes = i.edge.shape
    lane, offset = np.where(
        i.edge[((i.head[:, None] + np.arange(n)) % n), np.arange(lanes)[:, None]]
        & replay.LINK_BIT
    )
    row = (i.head[lane] + offset) % n
    dst = (row + 1) % n
    return replay.Batch(
        s.obs[row, lane],
        s.act[row, lane],
        s.reward[dst, lane] - s.reward[row, lane],
        (i.edge[row, lane] & replay.BOOTSTRAP_BIT) != 0,
        s.obs[dst, lane],
    )


def seed(
    initial_obs: ArrayLike,
    capacity: int,
    batch: replay.Batch[ArrayLike],
    *,
    action_dim: int,
    discrete: bool,
    device: jax.Device,
) -> replay.Replay:
    """Pack archived edges into a new ring, leaving fresh live heads.

    Adjacent matching observations share a node. Every discontinuity gets
    its own unlinked endpoint; no fictitious transitions are introduced.
    """
    obs, act, reward, bootstrap, next_obs = _validate(batch)
    initial_obs = np.asarray(initial_obs, np.float32)
    lanes = len(initial_obs)
    assert 0 < lanes
    assert capacity % lanes == 0, "capacity must divide into equal lanes"
    assert 3 <= capacity // lanes, "each lane needs source, successor and reset nodes"
    assert capacity < 2**31, "ring indices use signed int32"
    if obs.shape[1:] != initial_obs.shape[1:]:
        raise ValueError(f"obs: expected observation shape {initial_obs.shape[1:]}, got {obs.shape[1:]}")
    action_shape = () if discrete else (action_dim,)
    if act.shape[1:] != action_shape:
        raise ValueError(f"act: expected action shape {action_shape}, got {act.shape[1:]}")
    if discrete and (np.any(act < 0) or np.any(action_dim <= act)):
        raise ValueError(f"act: expected indices in [0, {action_dim}), got range [{act.min()}, {act.max()}]")
    n = capacity // lanes
    shape = (n, lanes)
    edge = np.zeros(shape, np.uint8)
    storage = replay.Storage(
        np.zeros((*shape, *obs.shape[1:]), np.float32),
        np.zeros((*shape, *act.shape[1:]), act.dtype),
        np.zeros(shape, np.float32),
    )
    head = np.empty(lanes, np.int32)
    for lane, indices in enumerate(np.array_split(np.arange(len(reward)), lanes)):
        cursor = 0
        if len(indices):
            # Split only at discontinuities; terminal edges never share a reset.
            split = (
                np.flatnonzero(
                    ~bootstrap[indices[:-1]]
                    | np.any(next_obs[indices[:-1]] != obs[indices[1:]], axis=1)
                )
                + 1
            )
            for chain in np.split(indices, split):
                end = cursor + len(chain)
                if n <= end + 1:
                    raise ValueError(
                        f"replay archive does not fit in lane {lane}: "
                        f"needs at least {end + 2} nodes, has {n}; increase --capacity"
                    )
                storage.obs[cursor:end, lane] = obs[chain]
                storage.obs[end, lane] = next_obs[chain[-1]]
                storage.act[cursor:end, lane] = act[chain]
                storage.reward[cursor + 1 : end + 1, lane] = np.cumsum(
                    reward[chain], dtype=np.float64
                )
                edge[cursor:end, lane] = np.where(
                    bootstrap[chain], replay.LINKED, replay.TERMINAL
                )
                cursor = end + 1
        storage.obs[cursor, lane] = initial_obs[lane]
        head[lane] = (cursor + 1) % n
    extent = np.asarray(
        max(1, int(np.max(np.where(head == 0, n, head)))), dtype=np.int32
    )
    index = replay.Index(edge, head, extent, np.asarray(len(reward), dtype=np.int32))
    return jax.device_put(replay.Replay(index, storage), device)

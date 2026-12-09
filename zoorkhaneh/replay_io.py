"""Portable transition archives. No device, ring shape or pickle on disk."""

from os import PathLike

import jax
import numpy as np
from jax.typing import ArrayLike

from . import replay


def _validate(batch: replay.Batch[ArrayLike]) -> replay.Batch[np.ndarray]:
    obs, act, reward, bootstrap, next_obs = map(np.asarray, batch)
    n = len(reward) if reward.ndim == 1 else -1
    if (
        n < 1
        or obs.ndim != 2
        or obs.shape != next_obs.shape
        or obs.shape[0] != n
        or act.ndim not in (1, 2)
        or act.shape[0] != n
        or bootstrap.shape != (n,)
        or obs.dtype != np.float32
        or next_obs.dtype != np.float32
        or reward.dtype != np.float32
        or bootstrap.dtype != np.bool_
        or act.dtype != (np.int32 if act.ndim == 1 else np.float32)
        or not all(np.isfinite(x).all() for x in (obs, act, reward, next_obs))
    ):
        raise ValueError("invalid replay archive arrays")
    if act.ndim == 2 and np.any(1 < np.abs(act)):
        raise ValueError("continuous actions must be normalized to [-1, 1]")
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
        if data["version"].item() != 1 or data["env_id"].item() != env_id:
            raise ValueError(f"incompatible replay archive: {path} (expected {env_id})")
        return _validate(replay.Batch(*(data[k] for k in replay.Batch._fields)))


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
    if (
        lanes < 1
        or capacity % lanes
        or capacity // lanes < 3
        or 2**31 <= capacity
        or obs.shape[1:] != initial_obs.shape[1:]
        or act.shape[1:] != (() if discrete else (action_dim,))
        or (discrete and (np.any(act < 0) or np.any(action_dim <= act)))
    ):
        raise ValueError("replay archive is incompatible with the trainer")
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
                    raise ValueError("replay archive does not fit; increase --capacity")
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

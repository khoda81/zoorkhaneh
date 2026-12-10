"""Device-native node ring: three payload arrays and one topology byte.

Rows are time-major, lanes independent. A record owns its observation,
cumulative reward, and outgoing action/edge. No successor duplication.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax, random
from jax.typing import ArrayLike, DTypeLike

EMPTY = 0
TERMINAL = 2
LINKED = 3
LINK_BIT = 2
BOOTSTRAP_BIT = 1


class Storage[A = jax.Array](NamedTuple):
    obs: A
    act: A
    reward: A


class Index[A = jax.Array](NamedTuple):
    edge: A
    head: A
    extent: A
    size: A


class Replay[A = jax.Array](NamedTuple):
    index: Index[A]
    storage: Storage[A]


type Memory = Replay[jax.Array] | Replay[jax.Ref]


def as_refs(memory: Replay) -> Replay[jax.Ref]:
    """Convert the ring to mutable buffers on the observation storage device."""
    device = memory.storage.obs.device
    # Uncommitted arrays can migrate to the ambient default device when
    # converted to refs. Pin every leaf, including the small index arrays.
    with jax.default_device(device):
        return jax.tree.map(jax.new_ref, jax.device_put(memory, device))


@jax.jit
def snapshot_refs(memory: Replay[jax.Ref]) -> Replay:
    """Materialize an immutable snapshot for export, outside the hot path."""
    return jax.tree.map(lambda ref: ref[...], memory)


class Batch[A = jax.Array](NamedTuple):
    obs: A
    act: A
    reward: A
    bootstrap: A
    next_obs: A


class Step[A = jax.Array](NamedTuple):
    act: A
    reward: A
    next_obs: A
    terminated: A
    truncated: A
    reset_obs: A


def init(
    initial_obs: ArrayLike,
    capacity: int,
    action_shape: tuple[int, ...] = (),
    action_dtype: DTypeLike = jnp.float32,
) -> Replay:
    """Capacity counts nodes, including resets, and must divide into lanes."""
    initial_obs = jnp.asarray(initial_obs)
    lanes = initial_obs.shape[0]
    assert 0 < lanes
    assert capacity % lanes == 0, "capacity must divide into equal lanes"
    assert 3 <= capacity // lanes, "each lane needs source, successor and reset nodes"
    assert capacity < 2**31, "ring indices use signed int32"
    shape = (capacity // lanes, lanes)
    return Replay(
        Index(
            jnp.zeros(shape, jnp.uint8),
            jnp.ones(lanes, jnp.int32),
            jnp.int32(1),
            jnp.int32(0),
        ),
        Storage(
            jnp.zeros((*shape, *initial_obs.shape[1:]), initial_obs.dtype)
            .at[0]
            .set(initial_obs),
            jnp.zeros((*shape, *action_shape), action_dtype),
            jnp.zeros(shape, jnp.float32),
        ),
    )


def _lane_where(mask: jax.Array, yes: jax.Array, no: jax.Array) -> jax.Array:
    return jnp.where(mask.reshape(mask.shape + (1,) * (yes.ndim - mask.ndim)), yes, no)


def append(replay: Replay, step: Step) -> Replay:
    """One vector step; on closed lanes also append a separate reset node.

    next_obs must be the actual post-action observation, not the reset.
    reset_obs is ignored on continuing lanes. The initial node and every
    reset node have cumulative reward zero. Truncation still bootstraps.
    """
    i, s = replay
    n, lanes = i.edge.shape
    lane = jnp.arange(lanes)
    src = ((i.head - 1) % n, lane)
    dst = (i.head, lane)
    reset = ((i.head + 1) % n, lane)
    closed = step.terminated | step.truncated
    # The current source is unlinked; destination/reset may evict old edges.
    evicted = ((i.edge[dst] & LINK_BIT) != 0).sum(dtype=jnp.int32)
    evicted += (closed & ((i.edge[reset] & LINK_BIT) != 0)).sum(dtype=jnp.int32)
    edge = (
        i.edge.at[dst]
        .set(EMPTY)
        .at[src]
        .set(jnp.where(step.terminated, TERMINAL, LINKED).astype(jnp.uint8))
    )
    edge = edge.at[reset].set(jnp.where(closed, jnp.uint8(EMPTY), edge[reset]))
    obs = s.obs.at[dst].set(step.next_obs)
    obs = obs.at[reset].set(_lane_where(closed, step.reset_obs, obs[reset]))
    reward = s.reward.at[dst].set(s.reward[src] + step.reward)
    reward = reward.at[reset].set(jnp.where(closed, 0.0, reward[reset]))
    extent = jnp.maximum(
        i.extent,
        jnp.maximum(i.head.max() + 1, jnp.where(closed, reset[0] + 1, 0).max()),
    )
    return Replay(
        Index(
            edge,
            (i.head + 1 + closed.astype(jnp.int32)) % n,
            extent,
            i.size + lanes - evicted,
        ),
        Storage(obs, s.act.at[src].set(step.act), reward),
    )


@partial(jax.jit, donate_argnums=(0,))
def append_many(replay: Replay, steps: Step) -> Replay:
    """Time-major fixed-size chunk. The previous replay handle is donated."""
    return lax.scan(lambda r, step: (append(r, step), None), replay, steps)[0]


def append_ref(memory: Replay[jax.Ref], step: Step) -> None:
    """Same ring topology as append, but mutate only the affected slots."""
    i, s = memory
    n, lanes = i.edge.shape
    lane = jnp.arange(lanes)
    head = i.head[...]
    src = ((head - 1) % n, lane)
    dst = (head, lane)
    reset = ((head + 1) % n, lane)
    closed = step.terminated | step.truncated

    # Count evictions before overwriting either destination.
    evicted = ((i.edge[dst] & LINK_BIT) != 0).sum(dtype=jnp.int32)
    evicted += (closed & ((i.edge[reset] & LINK_BIT) != 0)).sum(dtype=jnp.int32)
    i.edge[dst] = jnp.zeros(lanes, jnp.uint8)
    i.edge[src] = jnp.where(step.terminated, TERMINAL, LINKED).astype(jnp.uint8)
    i.edge[reset] = jnp.where(closed, jnp.uint8(EMPTY), i.edge[reset])
    s.obs[dst] = step.next_obs
    s.obs[reset] = _lane_where(closed, step.reset_obs, s.obs[reset])
    s.reward[dst] = s.reward[src] + step.reward
    s.reward[reset] = jnp.where(closed, 0.0, s.reward[reset])
    s.act[src] = step.act
    i.extent[...] = jnp.maximum(
        i.extent[...],
        jnp.maximum(head.max() + 1, jnp.where(closed, reset[0] + 1, 0).max()),
    )
    i.head[...] = (head + 1 + closed.astype(jnp.int32)) % n
    i.size[...] = i.size[...] + lanes - evicted


@jax.jit
def append_many_ref(memory: Replay[jax.Ref], steps: Step) -> None:
    """Mutate refs in a scan without returning a replacement replay handle."""

    def body(_, step):
        append_ref(memory, step)
        return None, None

    lax.scan(body, None, steps)


def sample_indices(
    index: Index[jax.Array] | Index[jax.Ref],
    key: jax.Array,
    batch_size: int,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    """Uniform IID draws with replacement. PRECONDITION: index.size > 0.

    Device-side rejection over occupied high-water rows. A uint32 rejection
    threshold avoids even modulo bias in the bounded integer generation.
    No dynamic shapes, masks scanned across capacity, or host round trips.
    """
    _, lanes = index.edge.shape
    bound = (index.extent[...] * lanes).astype(jnp.uint32)
    threshold = (jnp.uint32(0) - bound) % bound

    def body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        key, chosen = carry
        key, sub = random.split(key)
        bits = random.bits(sub, chosen.shape, dtype=jnp.uint32)
        cand = (bits % bound).astype(jnp.int32)
        valid = (threshold <= bits) & (
            (index.edge[cand // lanes, cand % lanes] & LINK_BIT) != 0
        )
        return key, jnp.where((chosen < 0) & valid, cand, chosen)

    key, chosen = lax.while_loop(
        lambda c: jnp.any(c[1] < 0), body, (key, jnp.full((batch_size,), -1, jnp.int32))
    )
    return key, (chosen // lanes, chosen % lanes)


def gather(replay: Memory, indices: tuple[jax.Array, jax.Array]) -> Batch:
    i, s = replay
    row, lane = indices
    dst = ((row + 1) % i.edge.shape[0], lane)
    return Batch(
        s.obs[indices],
        s.act[indices],
        s.reward[dst] - s.reward[indices],
        (i.edge[indices] & BOOTSTRAP_BIT) != 0,
        s.obs[dst],
    )


@partial(jax.jit, static_argnames=("batch_size",))
def sample(replay: Memory, key: jax.Array, batch_size: int) -> tuple[jax.Array, Batch]:
    """Call only with a nonempty replay. Use host warmup before dispatch."""
    key, indices = sample_indices(replay.index, key, batch_size)
    return key, gather(replay, indices)


@jax.jit
def restart_lanes(memory: Replay, initial_obs: jax.Array) -> Replay:
    """Start fresh episodes without relinking any old transition to a new reset.

    Preserve the saved last observation (possibly a valid edge's successor).
    Append a separate unlinked zero-reward node in each lane, evicting any
    old outgoing edge at that position, exactly as with normal ring reuse.
    """
    i, s = memory
    n, lanes = i.edge.shape
    dst = (i.head, jnp.arange(lanes))
    evicted = ((i.edge[dst] & LINK_BIT) != 0).sum(dtype=jnp.int32)
    return Replay(
        Index(
            i.edge.at[dst].set(EMPTY),
            (i.head + 1) % n,
            jnp.maximum(i.extent, i.head.max() + 1),
            i.size - evicted,
        ),
        Storage(
            s.obs.at[dst].set(initial_obs),
            s.act,
            s.reward.at[dst].set(0.0),
        ),
    )

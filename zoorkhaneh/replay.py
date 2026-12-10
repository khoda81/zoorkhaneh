"""Device-native node ring: three payload arrays and one topology byte.

A flat circular ring with equally spaced synchronized write heads.
A node owns its observation, cumulative reward and outgoing edge.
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
    cursor: A
    extent: A
    lanes: A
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
    valid: A


class TemporalBatch[A = jax.Array](NamedTuple):
    """B windows of T edges and T+1 observations."""
    obs: A
    act: A
    cumulative_reward: A
    edge: A

    @property
    def valid(self):
        return (self.edge & LINK_BIT) != 0

    @property
    def bootstrap(self):
        return (self.edge & BOOTSTRAP_BIT) != 0

    @property
    def reward(self):
        return self.cumulative_reward[:, 1:] - self.cumulative_reward[:, :-1]


def init(
    initial_obs: ArrayLike,
    capacity: int,
    action_shape: tuple[int, ...] = (),
    action_dtype: DTypeLike = jnp.float32,
) -> Replay:
    """Capacity counts nodes, divided equally between synchronized heads."""
    initial_obs = jnp.asarray(initial_obs)
    lanes = initial_obs.shape[0]
    assert 0 < lanes
    assert capacity % lanes == 0, "capacity must divide into equal head spacing"
    assert 3 <= capacity // lanes, "each head needs source, successor and reset space"
    assert capacity < 2**31, "ring indices use signed int32"
    heads = jnp.arange(lanes) * (capacity // lanes)
    return Replay(
        Index(jnp.zeros(capacity, jnp.uint8), jnp.int32(0),
              jnp.int32(1), jnp.int32(lanes), jnp.int32(0)),
        Storage(
            jnp.zeros((capacity, *initial_obs.shape[1:]), initial_obs.dtype)
            .at[heads].set(initial_obs),
            jnp.zeros((capacity, *action_shape), action_dtype),
            jnp.zeros(capacity, jnp.float32),
        ),
    )


def _positions(cursor, capacity: int, lanes: int):
    # Unsigned arithmetic avoids overflow for large rings.
    src = ((cursor.astype(jnp.uint32) + jnp.arange(lanes, dtype=jnp.uint32)
            * (capacity // lanes)) % capacity).astype(jnp.int32)
    return src, (src + 1) % capacity


def _edge(step: Step):
    return jnp.where(step.valid, jnp.where(step.terminated, TERMINAL, LINKED), EMPTY).astype(jnp.uint8)


def append(memory: Replay, step: Step) -> Replay:
    """Exactly one new node per collector tick, including truncation padding."""
    i, s = memory
    capacity = i.edge.shape[0]
    lanes = step.reward.shape[0]
    src, dst = _positions(i.cursor, capacity, lanes)
    evicted = ((i.edge[dst] & LINK_BIT) != 0).sum(dtype=jnp.int32)
    return Replay(
        Index(
            i.edge.at[dst].set(EMPTY).at[src].set(_edge(step)),
            (i.cursor + 1) % capacity,
            jnp.minimum(i.extent, capacity // lanes - 1) + 1,
            i.lanes,
            i.size + step.valid.sum(dtype=jnp.int32) - evicted,
        ),
        Storage(
            s.obs.at[dst].set(step.next_obs),
            s.act.at[src].set(step.act),
            s.reward.at[dst].set(jnp.where(step.valid, s.reward[src] + step.reward, 0.0)),
        ),
    )


@partial(jax.jit, donate_argnums=(0,))
def append_many(memory: Replay, steps: Step) -> Replay:
    return lax.scan(lambda r, step: (append(r, step), None), memory, steps)[0]


def append_ref(memory: Replay[jax.Ref], step: Step) -> None:
    i, s = memory
    capacity = i.edge.shape[0]
    lanes = step.reward.shape[0]
    src, dst = _positions(i.cursor[...], capacity, lanes)
    evicted = ((i.edge[dst] & LINK_BIT) != 0).sum(dtype=jnp.int32)
    i.edge[dst] = jnp.zeros(lanes, jnp.uint8)
    i.edge[src] = _edge(step)
    s.obs[dst] = step.next_obs
    s.act[src] = step.act
    s.reward[dst] = jnp.where(step.valid, s.reward[src] + step.reward, 0.0)
    i.cursor[...] = (i.cursor[...] + 1) % capacity
    i.extent[...] = jnp.minimum(i.extent[...], capacity // lanes - 1) + 1
    i.size[...] = i.size[...] + step.valid.sum(dtype=jnp.int32) - evicted


@jax.jit
def append_many_ref(memory: Replay[jax.Ref], steps: Step) -> None:
    def body(_, step):
        append_ref(memory, step)
        return None, None
    lax.scan(body, None, steps)


def sample_indices(
    index: Index[jax.Array] | Index[jax.Ref],
    key: jax.Array,
    batch_size: int,
    temporal_size: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Uniform starts in the occupied rectangle; no edge rejection.

    Before filling, compress the unwritten gaps between heads in the logical
    address space. The skipped boundaries have EMPTY outgoing edges. Once
    full, this is simply a flat circular window.
    """
    capacity = index.edge.shape[0]
    extent = index.extent[...]
    lanes = index.lanes[...]
    bound = extent * lanes
    key, sub = random.split(key)
    starts = random.randint(sub, (batch_size,), 0, bound, dtype=jnp.int32)
    offsets = jnp.arange(temporal_size + 1, dtype=jnp.uint32) % bound.astype(jnp.uint32)
    logical = ((starts[:, None].astype(jnp.uint32) + offsets) % bound.astype(jnp.uint32)).astype(jnp.int32)
    return key, logical + (logical // extent) * (capacity // lanes - extent)


def gather(memory: Memory, indices: jax.Array) -> TemporalBatch:
    i, s = memory
    sources = indices[:, :-1]
    return TemporalBatch(s.obs[indices], s.act[sources], s.reward[indices], i.edge[sources])


@partial(jax.jit, static_argnames=("batch_size", "temporal_size"))
def sample(memory: Memory, key: jax.Array, batch_size: int, temporal_size: int = 1):
    key, indices = sample_indices(memory.index, key, batch_size, temporal_size)
    return key, gather(memory, indices)


@jax.jit
def restart_lanes(memory: Replay, initial_obs: jax.Array) -> Replay:
    """Insert a disconnected reset at each head, preserving old successors."""
    lanes = initial_obs.shape[0]
    return append(memory, Step(
        jnp.zeros((lanes, *memory.storage.act.shape[1:]), memory.storage.act.dtype),
        jnp.zeros(lanes, jnp.float32), initial_obs,
        jnp.zeros(lanes, bool), jnp.zeros(lanes, bool), jnp.zeros(lanes, bool),
    ))

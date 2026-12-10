"""Device-native node ring: three payload arrays and one topology byte.

A node owns its observation, cumulative reward and outgoing edge.
FlatReplay has no device-side writer state. Replay is the legacy synchronized
collector layout, retained until the Python orchestrator is retired.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax, random
from jax.typing import ArrayLike, DTypeLike

# Re-export the data contract for existing replay callers.
from ..experience import (
    BOOTSTRAP_BIT,
    EMPTY,
    LINK_BIT,
    LINKED,
    TERMINAL,
    Batch,
    Step,
    TemporalBatch,
)

__all__ = [
    "BOOTSTRAP_BIT",
    "EMPTY",
    "LINKED",
    "LINK_BIT",
    "TERMINAL",
    "Batch",
    "FlatReplay",
    "Index",
    "Memory",
    "Patch",
    "Replay",
    "Step",
    "Storage",
    "TemporalBatch",
    "append",
    "append_many",
    "append_many_ref",
    "append_ref",
    "as_refs",
    "flat_init",
    "gather",
    "init",
    "patch",
    "patch_ref",
    "restart_lanes",
    "sample",
    "sample_indices",
    "snapshot_refs",
]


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


class FlatReplay[A = jax.Array](NamedTuple):
    edge: A
    storage: Storage[A]


type Memory = Replay[jax.Array] | Replay[jax.Ref] | FlatReplay[jax.Array] | FlatReplay[jax.Ref]


class Patch[A = jax.Array](NamedTuple):
    """Unique final writes; capacity is the out-of-bounds padding index."""
    nodes: A
    obs: A
    reward: A
    sources: A
    edge: A
    act: A


def flat_init(
    capacity: int, observation_shape: tuple[int, ...],
    action_shape: tuple[int, ...] = (), action_dtype: DTypeLike = jnp.float32,
    observation_dtype: DTypeLike = jnp.float32,
) -> FlatReplay:
    if not 2 <= capacity < 2**31:
        raise ValueError("capacity must be in [2, 2**31)")
    return FlatReplay(
        jnp.zeros(capacity, jnp.uint8),
        Storage(jnp.zeros((capacity, *observation_shape), observation_dtype),
                jnp.zeros((capacity, *action_shape), action_dtype),
                jnp.zeros(capacity, jnp.float32)),
    )


@partial(jax.jit, donate_argnums=(0,))
def patch(memory: FlatReplay, writes: Patch) -> FlatReplay:
    e, s = memory
    return FlatReplay(
        e.at[writes.sources].set(writes.edge, mode="drop"),
        Storage(s.obs.at[writes.nodes].set(writes.obs, mode="drop"),
                s.act.at[writes.sources].set(writes.act, mode="drop"),
                s.reward.at[writes.nodes].set(writes.reward, mode="drop")),
    )


@jax.jit
def patch_ref(memory: FlatReplay[jax.Ref], writes: Patch) -> None:
    # Ref indexing has no drop mode. Use functional scatters on the refs'
    # underlying values to support the same padded patch representation.
    e, s = memory
    e[...] = e[...].at[writes.sources].set(writes.edge, mode="drop")
    s.obs[...] = s.obs[...].at[writes.nodes].set(writes.obs, mode="drop")
    s.act[...] = s.act[...].at[writes.sources].set(writes.act, mode="drop")
    s.reward[...] = s.reward[...].at[writes.nodes].set(writes.reward, mode="drop")


def as_refs(memory: Memory):
    """Convert the ring to mutable buffers on the observation storage device."""
    device = memory.storage.obs.device
    # Uncommitted arrays can migrate to the ambient default device when
    # converted to refs. Pin every leaf, including the small index arrays.
    with jax.default_device(device):
        return jax.tree.map(jax.new_ref, jax.device_put(memory, device))


@jax.jit
def snapshot_refs(memory: Memory):
    """Materialize an immutable snapshot for export, outside the hot path."""
    return jax.tree.map(lambda ref: ref[...], memory)



def init(
    initial_obs: ArrayLike,
    lane_capacity: int,
    action_shape: tuple[int, ...] = (),
    action_dtype: DTypeLike = jnp.float32,
) -> Replay:
    """Allocate lane_capacity nodes per synchronized write head."""
    initial_obs = jnp.asarray(initial_obs)
    lanes = initial_obs.shape[0]
    assert 0 < lanes
    assert 2 <= lane_capacity, "each head needs distinct source and successor nodes"
    capacity = lanes * lane_capacity
    assert capacity < 2**31, "ring indices use signed int32"
    heads = jnp.arange(lanes) * lane_capacity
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
    index, s = memory
    edge = index if isinstance(memory, FlatReplay) else index.edge
    sources = indices[:, :-1]
    return TemporalBatch(s.obs[indices], s.act[sources], s.reward[indices], edge[sources])


@partial(jax.jit, static_argnames=("batch_size", "temporal_size"))
def sample(memory: Memory, key: jax.Array, batch_size: int, temporal_size: int = 1):
    if isinstance(memory, FlatReplay):
        capacity = memory.edge.shape[0]
        key, sub = random.split(key)
        starts = random.randint(sub, (batch_size,), 0, capacity, dtype=jnp.int32)
        offsets = jnp.arange(temporal_size + 1, dtype=jnp.uint32) % capacity
        indices = ((starts[:, None].astype(jnp.uint32) + offsets) % capacity).astype(jnp.int32)
    else:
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

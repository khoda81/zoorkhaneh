"""Device-native node ring: three payload arrays and one topology byte.

Each node stores an observation and its outgoing edge (action, immediate
reward and topology).
FlatReplay has no device-side writer state.
"""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax, random
from jax.typing import DTypeLike

# Re-export the data contract for existing replay callers.
from ..experience import (
    BOOTSTRAP_BIT,
    EMPTY,
    LINK_BIT,
    LINKED,
    TERMINAL,
    TemporalBatch,
)

__all__ = [
    "BOOTSTRAP_BIT",
    "EMPTY",
    "LINKED",
    "LINK_BIT",
    "TERMINAL",
    "FlatReplay",
    "Memory",
    "Patch",
    "Storage",
    "TemporalBatch",
    "as_refs",
    "flat_init",
    "gather",
    "patch",
    "patch_ref",
    "sample",
    "sample_context",
    "snapshot_refs",
]


class Storage[A = jax.Array](NamedTuple):
    obs: Any
    act: A
    reward: A


class FlatReplay[A = jax.Array](NamedTuple):
    edge: A
    storage: Storage[A]


type Memory = FlatReplay[jax.Array] | FlatReplay[jax.Ref]


class Patch[A = jax.Array](NamedTuple):
    """Unique final writes; capacity is the out-of-bounds padding index."""
    nodes: A
    obs: Any
    sources: A
    edge: A
    act: A
    reward: A


def flat_init(
    capacity: int, observation_shape: Any,
    action_shape: tuple[int, ...] = (), action_dtype: DTypeLike = jnp.float32,
    observation_dtype: DTypeLike = jnp.float32,
    *, initial_observation: Any = None,
) -> FlatReplay:
    if not 2 <= capacity < 2**31:
        raise ValueError("capacity must be in [2, 2**31)")
    # Retain the shape-only convenience API for a single Box.
    if isinstance(observation_shape, tuple) and all(isinstance(d, int) for d in observation_shape):
        observation_shape = jax.ShapeDtypeStruct(observation_shape, observation_dtype)
    if initial_observation is None:
        obs = jax.tree.map(lambda x: jnp.zeros((capacity, *x.shape), x.dtype), observation_shape)
    else:
        obs = jax.tree.map(
            lambda spec, x: jnp.broadcast_to(jnp.asarray(x, spec.dtype), (capacity, *spec.shape)),
            observation_shape, initial_observation,
        )
    return FlatReplay(
        jnp.zeros(capacity, jnp.uint8),
        Storage(obs,
                jnp.zeros((capacity, *action_shape), action_dtype),
                jnp.zeros(capacity, jnp.float32)),
    )


def patch(memory: FlatReplay, writes: Patch) -> FlatReplay:
    e, s = memory
    return FlatReplay(
        e.at[writes.sources].set(writes.edge, mode="drop"),
        Storage(jax.tree.map(lambda x, y: x.at[writes.nodes].set(y, mode="drop"), s.obs, writes.obs),
                s.act.at[writes.sources].set(writes.act, mode="drop"),
                s.reward.at[writes.sources].set(writes.reward, mode="drop")),
    )


@jax.jit
def patch_ref(memory: FlatReplay[jax.Ref], writes: Patch) -> None:
    # Ref indexing has no drop mode. Use functional scatters on the refs'
    # underlying values to support the same padded patch representation.
    e, s = memory
    e[...] = e[...].at[writes.sources].set(writes.edge, mode="drop")
    for ref, values in zip(jax.tree.leaves(s.obs), jax.tree.leaves(writes.obs), strict=True):
        ref[...] = ref[...].at[writes.nodes].set(values, mode="drop")
    s.act[...] = s.act[...].at[writes.sources].set(writes.act, mode="drop")
    s.reward[...] = s.reward[...].at[writes.sources].set(writes.reward, mode="drop")


def as_refs(memory: FlatReplay[jax.Array]) -> FlatReplay[jax.Ref]:
    """Convert the ring to mutable buffers on the observation storage device."""
    device = memory.edge.device
    # Uncommitted arrays can migrate to the ambient default device when
    # converted to refs. Pin every leaf, including edge metadata.
    with jax.default_device(device):
        return jax.tree.map(jax.new_ref, jax.device_put(memory, device))


@jax.jit
def snapshot_refs(memory: FlatReplay[jax.Ref]) -> FlatReplay[jax.Array]:
    """Materialize an immutable snapshot for export, outside the hot path."""
    return jax.tree.map(lambda ref: ref[...], memory)



def gather(memory: Memory, indices: jax.Array) -> TemporalBatch:
    edge, s = memory
    sources = indices[:, :-1]
    return TemporalBatch(jax.tree.map(lambda x: x[indices], s.obs), s.act[sources], s.reward[sources], edge[sources])


@partial(jax.jit, static_argnames=("batch_size", "temporal_size"))
def sample(memory: Memory, key: jax.Array, batch_size: int, temporal_size: int = 1):
    capacity = memory.edge.shape[0]
    key, sub = random.split(key)
    starts = random.randint(sub, (batch_size,), 0, capacity, dtype=jnp.int32)
    offsets = jnp.arange(temporal_size + 1, dtype=jnp.uint32) % capacity
    indices = ((starts[:, None].astype(jnp.uint32) + offsets) % capacity).astype(jnp.int32)
    return key, gather(memory, indices)


@partial(jax.jit, static_argnames=("batch_size", "temporal_size"))
def sample_context(memory: Memory, key: jax.Array, batch_size: int, temporal_size: int = 1):
    """Random disjoint windows, so a held-out edge cannot also occur as a key.

    Partition a randomly rotated ring, including a possibly short last window.
    Select nonempty windows without replacement. Pad missing rows with EMPTY.
    """
    cap = memory.edge.shape[0]
    count = (cap + temporal_size - 1) // temporal_size
    key, rotation, choice = random.split(key, 3)
    start = random.randint(rotation, (), 0, cap, dtype=jnp.uint32)
    offsets = jnp.arange(count * temporal_size, dtype=jnp.uint32)
    slots = ((start + offsets) % cap).astype(jnp.int32)
    live = ((memory.edge[slots] & LINK_BIT) != 0) & (offsets < cap)
    present = live.reshape(count, temporal_size).any(axis=1)
    priority = jnp.where(present, random.uniform(choice, (count,)), -1.0)
    k = min(count, batch_size)
    _, blocks = lax.top_k(priority, k)
    blocks = jnp.pad(blocks, (0, batch_size - k))
    pos = blocks[:, None].astype(jnp.uint32) * temporal_size
    offsets = pos + jnp.arange(temporal_size + 1, dtype=jnp.uint32)
    batch = gather(memory, ((start + offsets) % cap).astype(jnp.int32))
    valid = (jnp.arange(batch_size)[:, None] < k) & (offsets[:, :-1] < cap)
    return key, batch._replace(edge=jnp.where(valid, batch.edge, EMPTY))

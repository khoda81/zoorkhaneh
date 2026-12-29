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
from jax import random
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
    "sample_disjoint",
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


def sample_disjoint(memory: Memory, key: jax.Array, batch_size: int, temporal_size: int):
    """Uniform marginal starts without a repeated node in one conditioning set.

    Randomly rotate disjoint strata, then jitter a window inside each. Keep
    each live tail distinct, including when a window wraps around the ring.
    """
    capacity = memory.edge.shape[0]
    stride = capacity // batch_size
    width = temporal_size + 1
    if width > stride:
        raise ValueError("AIM needs capacity >= batch_size * (temporal_size + 1)")
    key, rotate, jitter = random.split(key, 3)
    offset = random.randint(rotate, (), 0, capacity, dtype=jnp.int32)
    starts = jnp.arange(batch_size, dtype=jnp.int32) * stride
    starts += random.randint(jitter, (batch_size,), 0, stride - width + 1, dtype=jnp.int32)
    nodes = starts[:, None] + jnp.arange(width, dtype=jnp.int32)
    indices = (nodes.astype(jnp.uint32) + offset.astype(jnp.uint32)) % capacity
    return key, gather(memory, indices.astype(jnp.int32))

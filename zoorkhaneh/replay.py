"""Device-native node ring: three payload arrays and one topology byte.

Rows are time-major, lanes independent. A record owns its observation,
cumulative reward, and outgoing action/edge. No successor duplication.
"""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax, random

EMPTY = 0
TERMINAL = 2
LINKED = 3
LINK_BIT = 2
BOOTSTRAP_BIT = 1


class Storage(NamedTuple):
    obs: jax.Array
    act: jax.Array
    reward: jax.Array


class Index(NamedTuple):
    edge: jax.Array
    head: jax.Array
    extent: jax.Array
    size: jax.Array


class Replay(NamedTuple):
    index: Index
    storage: Storage


class Batch(NamedTuple):
    obs: jax.Array
    act: jax.Array
    reward: jax.Array
    bootstrap: jax.Array
    next_obs: jax.Array


class Step(NamedTuple):
    act: jax.Array
    reward: jax.Array
    next_obs: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    reset_obs: jax.Array


def init(initial_obs, capacity, action_shape=(), action_dtype=jnp.float32):
    """Capacity counts nodes, including resets, and must divide into lanes."""
    initial_obs = jnp.asarray(initial_obs)
    lanes = initial_obs.shape[0]
    if lanes < 1 or capacity % lanes or capacity // lanes < 3:
        raise ValueError("capacity must be divisible by lanes, >=3 nodes/lane")
    if capacity >= 2**31:
        raise ValueError("capacity must fit in signed int32")
    shape = (capacity // lanes, lanes)
    return Replay(
        Index(jnp.zeros(shape, jnp.uint8), jnp.ones(lanes, jnp.int32),
              jnp.int32(1), jnp.int32(0)),
        Storage(jnp.zeros((*shape, *initial_obs.shape[1:]), initial_obs.dtype)
                .at[0].set(initial_obs),
                jnp.zeros((*shape, *action_shape), action_dtype),
                jnp.zeros(shape, jnp.float32)),
    )


def _lane_where(mask, yes, no):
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
    edge = i.edge.at[dst].set(EMPTY).at[src].set(
        jnp.where(step.terminated, TERMINAL, LINKED).astype(jnp.uint8))
    edge = edge.at[reset].set(jnp.where(closed, jnp.uint8(EMPTY), edge[reset]))
    obs = s.obs.at[dst].set(step.next_obs)
    obs = obs.at[reset].set(_lane_where(closed, step.reset_obs, obs[reset]))
    reward = s.reward.at[dst].set(s.reward[src] + step.reward)
    reward = reward.at[reset].set(jnp.where(closed, 0., reward[reset]))
    extent = jnp.maximum(i.extent, jnp.maximum(
        i.head.max() + 1, jnp.where(closed, reset[0] + 1, 0).max()))
    return Replay(
        Index(edge, (i.head + 1 + closed.astype(jnp.int32)) % n,
              extent, i.size + lanes - evicted),
        Storage(obs, s.act.at[src].set(step.act), reward),
    )


@partial(jax.jit, donate_argnums=(0,))
def append_many(replay, steps):
    """Time-major fixed-size chunk. The previous replay handle is donated."""
    return lax.scan(lambda r, step: (append(r, step), None), replay, steps)[0]


def sample_indices(index, key, batch_size):
    """Uniform IID draws with replacement. PRECONDITION: index.size > 0.

    Device-side rejection over occupied high-water rows. A uint32 rejection
    threshold avoids even modulo bias in the bounded integer generation.
    No dynamic shapes, masks scanned across capacity, or host round trips.
    """
    _, lanes = index.edge.shape
    bound = (index.extent * lanes).astype(jnp.uint32)
    threshold = (jnp.uint32(0) - bound) % bound

    def body(carry):
        key, chosen = carry
        key, sub = random.split(key)
        bits = random.bits(sub, chosen.shape, dtype=jnp.uint32)
        cand = (bits % bound).astype(jnp.int32)
        valid = ((bits >= threshold)
                 & ((index.edge[cand // lanes, cand % lanes] & LINK_BIT) != 0))
        return key, jnp.where((chosen < 0) & valid, cand, chosen)

    key, chosen = lax.while_loop(
        lambda c: jnp.any(c[1] < 0), body,
        (key, jnp.full((batch_size,), -1, jnp.int32)))
    return key, (chosen // lanes, chosen % lanes)


def gather(replay, indices):
    i, s = replay
    row, lane = indices
    dst = ((row + 1) % i.edge.shape[0], lane)
    return Batch(s.obs[indices], s.act[indices],
                 s.reward[dst] - s.reward[indices],
                 (i.edge[indices] & BOOTSTRAP_BIT) != 0,
                 s.obs[dst])


@partial(jax.jit, static_argnames=("batch_size",))
def sample(replay, key, batch_size):
    """Call only with a nonempty replay. Use host warmup before dispatch."""
    key, indices = sample_indices(replay.index, key, batch_size)
    return key, gather(replay, indices)

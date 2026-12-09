"""Probability-space projected regret descent and replay mass transfer.

The velocity is exact for directly optimized tabular probabilities. The neural
surrogate pulls it back through raw scores, not through the projection Jacobian.
It is an experimental update field, not the gradient of its displayed loss.
"""

from typing import Literal, get_args

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

type Policy = Literal["softmax", "simplex", "simplex-transfer"]

POLICIES = get_args(Policy.__value__)


def project(scores: jax.Array) -> jax.Array:
    """Euclidean projection onto the last-axis probability simplex."""
    x = scores - scores.max(-1, keepdims=True)
    u = jnp.flip(jnp.sort(x, axis=-1), axis=-1)
    k = jnp.arange(1, x.shape[-1] + 1, dtype=x.dtype)
    thresholds = (jnp.cumsum(u, axis=-1) - 1) / k
    count = (thresholds < u).sum(-1, keepdims=True)
    tau = jnp.take_along_axis(thresholds, count - 1, -1)
    return jnp.maximum(x - tau, 0)


def tangent(p: jax.Array, w: jax.Array) -> jax.Array:
    """Project w onto {v: sum(v)=0, v_i>=0 wherever p_i=0}."""
    free = 0 < p

    def center(active: jax.Array) -> jax.Array:
        return jnp.where(active, w, 0).sum(-1, keepdims=True) / active.sum(
            -1, keepdims=True
        )

    def prune(_: int, active: jax.Array) -> jax.Array:
        return free | (active & (center(active) <= w))

    active = jax.lax.fori_loop(0, p.shape[-1], prune, jnp.ones_like(free))
    return jnp.where(active, w - center(active), 0)


def replay_transfer(p: jax.Array, d: jax.Array, replay_prob: jax.Array) -> jax.Array:
    """Expected flow from challenger b to better replay action a."""
    improvement = jnp.maximum(d[..., None, :] - d[..., :, None], 0)
    flow = replay_prob[..., :, None] * p[..., None, :] * improvement**2
    return flow.sum(-1) - flow.sum(-2)


def velocity(
    p: jax.Array,
    d: jax.Array,
    replay_prob: jax.Array,
    *,
    transfer: bool = True,
) -> jax.Array:
    w = -(d**2)
    if transfer:
        w = w + replay_transfer(p, d, replay_prob)
    return tangent(p, w)


def empirical_replay_prob(
    obs: jax.Array,
    act: jax.Array,
    num_actions: int,
    dtype: DTypeLike,
) -> jax.Array:
    """Conditional action law of the minibatch, grouping identical states."""
    match = (obs[:, None, :] == obs[None, :, :]).all(-1).astype(dtype)
    counts = match @ jax.nn.one_hot(act, num_actions, dtype=dtype)
    return counts / match.sum(-1, keepdims=True)


def gap_surrogate(
    scores: jax.Array,
    d: jax.Array,
    replay_prob: jax.Array,
    *,
    transfer: bool = True,
) -> jax.Array:
    """Original gap value and critic derivative, prescribed actor direction.

    The critic receives the exact derivative of E_p[D²]. The actor's raw-score
    cotangent is minus the projected probability velocity; no probability
    multiplier or projection Jacobian blocks recovery of a zero-mass action.
    Shared neural weights and finite optimizer steps are not tabular flow.
    """
    p = jax.lax.stop_gradient(project(scores))
    v = jax.lax.stop_gradient(velocity(p, d, replay_prob, transfer=transfer))
    correction = ((scores - jax.lax.stop_gradient(scores)) * -v).sum(-1)
    return (p * d**2).sum(-1) + correction

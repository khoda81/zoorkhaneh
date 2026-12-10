"""Finite latent Q hypotheses with joint replay evidence.

One shared encoder outputs K complete discrete Q functions. The latent ID
is global (the same head at every state), not an independently drawn action.
The publication payload contains the Q network and global mixture logits.
"""
from math import isfinite
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.special import logsumexp, xlogy

from . import networks

if TYPE_CHECKING:
    from .rmrl import Actor, Model

type Loss = Literal["residual", "evidence"]


def validate(hypotheses: int, loss: str, beta: float) -> None:
    if hypotheses < 1:
        raise ValueError("hypotheses must be positive")
    if loss not in ("residual", "evidence"):
        raise ValueError("unknown latent loss")
    if not isfinite(beta) or beta <= 0:
        raise ValueError("evidence-beta must be finite and positive")


def init(model: "Model", key: jax.Array) -> "Actor":
    q = networks.init(
        key,
        (model.obs_dim, *model.hidden, model.hypotheses * model.action_dim),
        model.architecture,
        model.initializer,
    )
    # A bias-only affine block keeps the existing portable snapshot format.
    # No state-dependent mixing and no actor network.
    logits = networks.Weights(
        ((jnp.zeros((0, model.hypotheses)), jnp.zeros(model.hypotheses)),), ()
    )
    return q, logits


def q_values(model: "Model", actor: "Actor", obs: jax.Array) -> jax.Array:
    return model.apply(actor[0], obs).reshape(
        (*obs.shape[:-1], model.hypotheses, model.action_dim)
    )


def log_weights(model: "Model", actor: "Actor") -> jax.Array:
    logits = actor[1].affine[0][1]
    if model.latent_loss == "residual":
        logits = jnp.zeros_like(logits)
    return jax.nn.log_softmax(logits)


def action_probabilities(q: jax.Array, log_p: jax.Array) -> jax.Array:
    winners = jax.nn.one_hot(q.argmax(-1), q.shape[-1], dtype=q.dtype)
    return jnp.sum(winners * jnp.exp(log_p)[..., None], axis=-2)


def probabilities(model: "Model", actor: "Actor", obs: jax.Array) -> jax.Array:
    return action_probabilities(q_values(model, actor, obs), log_weights(model, actor))


def mean_q(model: "Model", actor: "Actor", obs: jax.Array) -> jax.Array:
    q = q_values(model, actor, obs)
    return jnp.sum(q * jnp.exp(log_weights(model, actor))[..., None], axis=-2)


def draw(
    model: "Model", actor: "Actor", obs: jax.Array, key: jax.Array
) -> tuple[jax.Array, jax.Array]:
    q = q_values(model, actor, obs)
    log_p = log_weights(model, actor)
    z = random.categorical(key, log_p, shape=obs.shape[:-1])
    selected = jnp.take_along_axis(q, z[..., None, None], axis=-2)[..., 0, :]
    a = selected.argmax(-1).astype(jnp.int32)
    p = action_probabilities(q, log_p)
    lp = jnp.log(jnp.take_along_axis(p, a[..., None], axis=-1)[..., 0])
    return a, lp


def residuals(
    q: jax.Array,
    qn: jax.Array,
    a: jax.Array,
    r: jax.Array,
    bootstrap: jax.Array,
    gamma: float,
    *,
    detach_value: bool = False,
) -> jax.Array:
    # Shape [batch, hypotheses]. Never mix the current and successor heads.
    current = jnp.take_along_axis(q, a[..., None, None], axis=-1)[..., 0]
    vn = qn.max(-1)
    if detach_value:
        vn = jax.lax.stop_gradient(vn)
    return r[..., None] + gamma * jnp.where(bootstrap[..., None], vn, 0.0) - current


def joint_evidence(
    errors: jax.Array, log_p: jax.Array, beta: float
) -> tuple[jax.Array, jax.Array]:
    """One hypothesis explains the whole batch; return loss and log responsibilities.

    Divide by beta * batch_size so K=1 exactly recovers mean squared
    residual in real arithmetic. This is a differentiable mixture fit,
    not persistent Bayesian conditioning of fixed hypotheses.
    """
    scores = log_p - beta * jnp.square(errors).sum(axis=0)
    return -logsumexp(scores) / (beta * errors.shape[0]), jax.nn.log_softmax(scores)


def loss(
    model: "Model",
    actor: "Actor",
    batch: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    gamma: float,
    *,
    detach_value: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    s, a, r, bootstrap, sn = batch
    q, qn = q_values(model, actor, jnp.stack((s, sn)))
    e = residuals(q, qn, a, r, bootstrap, gamma, detach_value=detach_value)
    log_p = log_weights(model, actor)
    p = jnp.exp(log_p)
    per_head = jnp.square(e).mean(axis=0)
    bellman = jnp.sum(p * per_head)
    if model.latent_loss == "evidence":
        total, log_post = joint_evidence(e, log_p, model.evidence_beta)
    else:
        total, log_post = bellman, log_p
    post = jnp.exp(log_post)
    action_p = action_probabilities(q, log_p)
    return total, dict(
        loss=total,
        bellman_loss=bellman,
        actor_gap_loss=jnp.zeros_like(total),
        uniform_bellman_loss=per_head.mean(),
        hypothesis_disagreement=q.std(axis=-2).mean(),
        hypothesis_entropy=-jnp.sum(xlogy(p, p)),
        effective_hypotheses=1 / jnp.sum(p**2),
        evidence_effective_hypotheses=1 / jnp.sum(post**2),
        actor_entropy=-jnp.sum(xlogy(action_p, action_p), axis=-1).mean(),
    )

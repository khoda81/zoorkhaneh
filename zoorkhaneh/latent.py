"""Gaussian latent-conditioned direct Q with full Bellman residual gradients."""

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import random

from . import networks

if TYPE_CHECKING:
    from .rmrl import Model


def init(model: "Model", key: jax.Array) -> networks.Weights:
    cnn = model.architecture == "cnn"
    return networks.init(
        key,
        (model.obs_dim + (0 if cnn else model.latent_dim), *model.hidden, model.action_dim),
        model.architecture,
        model.initializer,
        context_dim=model.latent_dim if cnn else 0,
    )


def q_values(
    model: "Model", weights: networks.Weights, obs: jax.Array, z: jax.Array
) -> jax.Array:
    if model.architecture == "cnn":
        return networks.forward(weights, obs, "cnn", context=z)
    obs = jnp.broadcast_to(obs, (*z.shape[:-1], obs.shape[-1]))
    return model.apply(weights, jnp.concatenate((obs, z), axis=-1))


def sample_z(model: "Model", obs: jax.Array, key: jax.Array) -> jax.Array:
    return random.normal(key, (*obs.shape[:-1], model.latent_dim), dtype=obs.dtype)


def draw(
    model: "Model", weights: networks.Weights, obs: jax.Array, key: jax.Array
) -> jax.Array:
    return q_values(model, weights, obs, sample_z(model, obs, key)).argmax(-1).astype(jnp.int32)


def evaluation_q(model: "Model", weights: networks.Weights, obs: jax.Array) -> jax.Array:
    # Deterministic numerical approximation for diagnostics and greedy
    # evaluation only. Collection and training draw fresh Gaussian latents.
    if not model.latent_dim:
        return q_values(model, weights, obs, jnp.empty((1, *obs.shape[:-1], 0), obs.dtype))
    if model.latent_dim == 1:
        from jax.scipy.special import ndtri

        z = ndtri((jnp.arange(16, dtype=obs.dtype) + .5) / 16)[:, None]
    else:
        z = random.normal(random.key(0), (8, model.latent_dim), dtype=obs.dtype)
        z = jnp.concatenate((z, -z), axis=0)
    z = z.reshape((16, *((1,) * (obs.ndim - 1)), model.latent_dim))
    z = jnp.broadcast_to(z, (16, *obs.shape[:-1], model.latent_dim))
    return q_values(model, weights, obs, z)


def mean_q(model: "Model", weights: networks.Weights, obs: jax.Array) -> jax.Array:
    return evaluation_q(model, weights, obs).mean(axis=0)


def probabilities(model: "Model", weights: networks.Weights, obs: jax.Array) -> jax.Array:
    q = evaluation_q(model, weights, obs)
    return jax.nn.one_hot(q.argmax(-1), model.action_dim, dtype=q.dtype).mean(axis=0)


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
    current = jnp.take_along_axis(q, a[..., None], axis=-1)[..., 0]
    vn = qn.max(-1)
    if detach_value:
        vn = jax.lax.stop_gradient(vn)
    return r + gamma * jnp.where(bootstrap, vn, 0.0) - current


def loss(
    model: "Model",
    weights: networks.Weights,
    batch: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    key: jax.Array,
    gamma: float,
    *,
    detach_value: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    s, a, r, bootstrap, sn = batch
    z = sample_z(model, s, key)
    # One independent latent per replay transition, shared between both
    # endpoints. No actor, target network, mixture weights or temperature.
    q, qn = q_values(model, weights, jnp.stack((s, sn)), jnp.stack((z, z)))
    e = residuals(q, qn, a, r, bootstrap, gamma, detach_value=detach_value)
    bellman = jnp.square(e).mean()
    return bellman, dict(loss=bellman, bellman_loss=bellman, actor_gap_loss=jnp.zeros_like(bellman))

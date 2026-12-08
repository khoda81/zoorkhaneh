"""Current-state split anchored RMRL, independent of collection/replay."""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import random


@dataclass(frozen=True)
class Model:
    obs_dim: int
    action_dim: int
    discrete: bool
    hidden: tuple[int, ...] = (64, 64)
    bins: int = 16


class Params(NamedTuple):
    actor: tuple
    value: tuple
    feature: tuple
    anchor: tuple


def _mlp_init(key, sizes):
    keys = random.split(key, len(sizes) - 1)
    return tuple((random.uniform(k, (a, b), minval=-a**-.5, maxval=a**-.5),
                  jnp.zeros(b, jnp.float32))
                 for k, a, b in zip(keys, sizes[:-1], sizes[1:]))


def mlp(net, x):
    for w, b in net[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = net[-1]
    return x @ w + b


def init(model, key):
    k1, k2, k3, k4 = random.split(key, 4)
    h = model.hidden
    if model.discrete:
        actor = (_mlp_init(k1, (model.obs_dim, *h, model.action_dim)),)
        feature = _mlp_init(k3, (model.obs_dim, *h, model.action_dim))
        anchor = ()
    else:
        actor = tuple(_mlp_init(k, (model.obs_dim + i, *h, model.bins))
                      for i, k in enumerate(random.split(k1, model.action_dim)))
        feature = _mlp_init(k3, (model.obs_dim + model.action_dim, *h, h[-1]))
        anchor = _mlp_init(k4, (model.obs_dim, *h, model.action_dim))
    return Params(actor, _mlp_init(k2, (model.obs_dim, *h, 1)), feature, anchor)


def draw(model, actor, obs, key):
    """Fixed action sample and differentiable joint log mass/density."""
    if model.discrete:
        lp = jax.nn.log_softmax(mlp(actor[0], obs))
        a = random.categorical(key, lp, axis=-1).astype(jnp.int32)
        return a, jnp.take_along_axis(lp, a[..., None], -1)[..., 0]
    coords, scores = [], []
    for net, k in zip(actor, random.split(key, model.action_dim)):
        kc, ku = random.split(k)
        lp = jax.nn.log_softmax(mlp(net, jnp.concatenate((obs, *coords), -1)))
        b = random.categorical(kc, lp, axis=-1)
        u = random.uniform(ku, b.shape, dtype=obs.dtype)
        a = 2 * (b.astype(obs.dtype) + u) / model.bins - 1
        coords.append(jax.lax.stop_gradient(a[..., None]))
        scores.append(jnp.take_along_axis(lp, b[..., None], -1)[..., 0])
    return jnp.concatenate(coords, -1), (
        sum(scores) + model.action_dim * jnp.log(model.bins / 2))


def greedy(model, actor, obs):
    if model.discrete:
        return mlp(actor[0], obs).argmax(-1).astype(jnp.int32)
    coords = []
    for net in actor:
        b = mlp(net, jnp.concatenate((obs, *coords), -1)).argmax(-1)
        coords.append((2 * (b.astype(obs.dtype) + .5) / model.bins - 1)[..., None])
    return jnp.concatenate(coords, -1)


def all_distances(params, obs):
    h = mlp(params.feature, obs)
    return jnp.square(h - h.min(-1, keepdims=True))


def distance(model, params, obs, act):
    if model.discrete:
        return jnp.take_along_axis(all_distances(params, obs),
                                   act[..., None], -1)[..., 0]
    mu = jnp.tanh(mlp(params.anchor, obs))
    ha = mlp(params.feature, jnp.concatenate((obs, act), -1))
    hm = mlp(params.feature, jnp.concatenate((obs, mu), -1))
    return jnp.square(ha - hm).sum(-1)


def score_product(d1, d2, lp1, lp2):
    lp = lp1 + lp2
    return d1 * d2 * jnp.exp(lp - jax.lax.stop_gradient(lp))


def loss(model, params, batch, key, gamma, mode="double"):
    """Joint full gradient of the Bellman residual + current-state gap."""
    s, a, r, bootstrap, sn = batch
    v = mlp(params.value, s)[..., 0]
    vn = mlp(params.value, sn)[..., 0]
    e = r + gamma * jnp.where(bootstrap, vn, 0.) - v + distance(model, params, s, a)
    if mode == "exact":
        if not model.discrete:
            raise ValueError("exact gap only supports discrete actions")
        p = jax.nn.softmax(mlp(params.actor[0], s))
        gap = jnp.square((p * all_distances(params, s)).sum(-1))
    elif mode == "double":
        k1, k2 = random.split(key)
        b1, lp1 = draw(model, params.actor, s, k1)
        b2, lp2 = draw(model, params.actor, s, k2)
        d1 = distance(model, params, s, b1)
        d2 = distance(model, params, s, b2)
        gap = score_product(d1, d2, lp1, lp2)
    else:
        raise ValueError("unknown gap mode")
    bellman = jnp.square(e).mean()
    actor_gap = gap.mean()
    total = bellman + actor_gap
    return total, {"loss": total, "bellman_loss": bellman, "actor_gap_loss": actor_gap}

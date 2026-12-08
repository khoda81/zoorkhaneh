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
    critic: str = "anchored"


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
    if model.critic not in ("anchored", "direct"):
        raise ValueError("unknown critic")
    if model.critic == "direct" and not model.discrete:
        raise ValueError("direct Q critic requires discrete actions")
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
    value = () if model.critic == "direct" else _mlp_init(k2, (model.obs_dim, *h, 1))
    return Params(actor, value, feature, anchor)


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


def all_distances(params, obs, *, critic="anchored"):
    h = mlp(params.feature, obs)
    if critic == "direct":
        return h.max(-1, keepdims=True) - h
    return jnp.square(h - h.min(-1, keepdims=True))


def distance(model, params, obs, act):
    if model.discrete:
        return jnp.take_along_axis(all_distances(params, obs, critic=model.critic),
                                   act[..., None], -1)[..., 0]
    mu = jnp.tanh(mlp(params.anchor, obs))
    ha = mlp(params.feature, jnp.concatenate((obs, act), -1))
    hm = mlp(params.feature, jnp.concatenate((obs, mu), -1))
    return jnp.square(ha - hm).sum(-1)


def score_product(d1, d2, lp1, lp2):
    lp = lp1 + lp2
    # Unit-valued linear surrogate: identical value and first derivative
    # to exp(lp - stop_gradient(lp)), but NOT the same higher derivatives.
    return d1 * d2 * (1. + (lp - jax.lax.stop_gradient(lp)))


def _select(values, a):
    return jnp.take_along_axis(values, a[..., None], -1)[..., 0]


def draw_pair(model, actor, obs, key):
    """Two independent draws; preserve the reference per-draw PRNG streams."""
    keys = random.split(key, 2)
    if model.discrete:
        lp = jax.nn.log_softmax(mlp(actor[0], obs))
        a = jax.vmap(lambda k: random.categorical(k, lp, axis=-1))(keys)
        a = a.astype(jnp.int32)
        scores = jax.vmap(lambda x: _select(lp, x))(a)
        return a[0], a[1], scores[0], scores[1]

    # Each coordinate keeps the same keys as two separate draw() calls.
    keys = jax.vmap(lambda k: random.split(k, model.action_dim))(keys)
    coords, scores = [], []
    for i, net in enumerate(actor):
        kc, ku = jax.vmap(lambda k: random.split(k, 2))(keys[:, i]).swapaxes(0, 1)
        if i == 0:
            lp = jax.nn.log_softmax(mlp(net, obs))
            lp = jnp.broadcast_to(lp, (2, *lp.shape))
        else:
            ss = jnp.broadcast_to(obs, (2, *obs.shape))
            x = jnp.concatenate((ss, *coords), -1)
            lp = jax.nn.log_softmax(mlp(net, x))
        b = jax.vmap(lambda k, p: random.categorical(k, p, axis=-1))(kc, lp)
        u = jax.vmap(lambda k: random.uniform(k, b.shape[1:], dtype=obs.dtype))(ku)
        a = 2 * (b.astype(obs.dtype) + u) / model.bins - 1
        coords.append(jax.lax.stop_gradient(a[..., None]))
        scores.append(_select(lp, b))
    a = jnp.concatenate(coords, -1)
    lp = sum(scores) + model.action_dim * jnp.log(model.bins / 2)
    return a[0], a[1], lp[0], lp[1]


def continuous_distances(model, params, obs, actions):
    """Evaluate the anchor once and batch all feature evaluations."""
    mu = jnp.tanh(mlp(params.anchor, obs))
    actions = jnp.stack((*actions, mu))
    # Factor the first affine layer across shared state and varying actions.
    # This changes floating-point summation order, not the mathematical map.
    (w, bias), *rest = params.feature
    state_part = obs @ w[:model.obs_dim] + bias
    action_part = actions @ w[model.obs_dim:]
    hidden = state_part + action_part
    h = mlp(rest, jnp.tanh(hidden)) if rest else hidden
    return jnp.square(h[:-1] - h[-1]).sum(-1)


def score_square(d, lp):
    """Unbiased first derivative of E_pi[D**2] for a fixed sampled action."""
    return jnp.square(d) * (1. + (lp - jax.lax.stop_gradient(lp)))


def loss(model, params, batch, key, gamma, mode="double", *, detach_value=False):
    """Bellman residual + current-state gap; optional successor semi-gradient."""
    s, a, r, bootstrap, sn = batch
    if model.critic == "direct":
        q, qn = mlp(params.feature, jnp.stack((s, sn)))
        vn = qn.max(-1)
        d = q.max(-1, keepdims=True) - q
        current_q = _select(q, a)
    else:
        v, vn = mlp(params.value, jnp.stack((s, sn)))[..., 0]
    if detach_value:
        vn = jax.lax.stop_gradient(vn)
    if model.discrete:
        if model.critic != "direct":
            d = all_distances(params, s)
            da = _select(d, a)
        if mode == "exact":
            p = jax.nn.softmax(mlp(params.actor[0], s))
            gap = jnp.square((p * d).sum(-1))
        elif mode == "single-exact":
            p = jax.nn.softmax(mlp(params.actor[0], s))
            gap = (p * jnp.square(d)).sum(-1)
        elif mode == "single":
            b, lp = draw(model, params.actor, s, key)
            gap = score_square(_select(d, b), lp)
        elif mode == "double":
            b1, b2, lp1, lp2 = draw_pair(model, params.actor, s, key)
            gap = score_product(_select(d, b1), _select(d, b2), lp1, lp2)
        else:
            raise ValueError("unknown gap mode")
    else:
        if mode == "single":
            b, lp = draw(model, params.actor, s, key)
            da, db = continuous_distances(model, params, s, (a, b))
            gap = score_square(db, lp)
        elif mode == "double":
            b1, b2, lp1, lp2 = draw_pair(model, params.actor, s, key)
            da, d1, d2 = continuous_distances(model, params, s, (a, b1, b2))
            gap = score_product(d1, d2, lp1, lp2)
        else:
            raise ValueError("continuous actions require single or double mode")
    target = r + gamma * jnp.where(bootstrap, vn, 0.)
    e = target - current_q if model.critic == "direct" else target - v + da
    bellman = jnp.square(e).mean()
    actor_gap = gap.mean()
    total = bellman + actor_gap
    return total, {"loss": total, "bellman_loss": bellman, "actor_gap_loss": actor_gap}

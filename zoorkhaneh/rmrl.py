"""Current-state split anchored RMRL, independent of collection/replay."""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import random

from . import networks, simplex

REGRET_GAPS = ("squared", "linear")


@dataclass(frozen=True)
class Model:
    obs_dim: int
    action_dim: int
    discrete: bool
    hidden: tuple[int, ...] = (64, 64)
    bins: int = 16
    critic: str = "anchored"
    architecture: str = "silu"
    initializer: str = "native"
    feature_dim: int = 64
    policy: str = "softmax"

    def __post_init__(self):
        if self.policy not in simplex.POLICIES:
            raise ValueError("unknown policy")
        if self.policy == "simplex-transfer" and not self.discrete:
            raise ValueError("simplex-transfer requires discrete actions")
        if self.architecture not in networks.ARCHITECTURES or self.initializer not in networks.INITIALIZERS:
            raise ValueError("unknown architecture or initializer")
        if any(width < 1 for width in self.hidden) or self.feature_dim < 1:
            raise ValueError("network widths must be positive")
        if self.architecture in networks.RESIDUAL and (len(self.hidden) < 2 or len(set(self.hidden)) != 1):
            raise ValueError("residual networks require at least two equal hidden widths")
        if self.critic not in ("anchored", "direct"):
            raise ValueError("unknown critic")
        if self.critic == "direct" and not self.discrete:
            raise ValueError("direct Q critic requires discrete actions")

    def apply(self, weights, x):
        return networks.forward(weights, x, self.architecture)


class Params(NamedTuple):
    actor: tuple
    value: tuple
    feature: tuple
    anchor: tuple


def init(model, key):
    def build(key, inputs, outputs):
        return networks.init(key, (inputs, *model.hidden, outputs), model.architecture, model.initializer)

    k1, k2, k3, k4 = random.split(key, 4)
    if model.discrete:
        actor = (build(k1, model.obs_dim, model.action_dim),)
        feature = build(k3, model.obs_dim, model.action_dim)
        anchor = ()
    else:
        actor = tuple(build(k, model.obs_dim + i, model.bins)
                      for i, k in enumerate(random.split(k1, model.action_dim)))
        feature = build(k3, model.obs_dim + model.action_dim, model.feature_dim)
        anchor = build(k4, model.obs_dim, model.action_dim)
    value = () if model.critic == "direct" else build(k2, model.obs_dim, 1)
    return Params(actor, value, feature, anchor)


def policy_probabilities(model, actor, obs):
    """Categorical masses for discrete policies (including exact zeros)."""
    if not model.discrete:
        raise ValueError("policy_probabilities requires discrete actions")
    scores = model.apply(actor[0], obs)
    return jax.nn.softmax(scores) if model.policy == "softmax" else simplex.project(scores)


def _log_masses(scores, policy):
    if policy == "softmax":
        return jax.nn.log_softmax(scores)
    p = simplex.project(scores)
    return jnp.where(p > 0, jnp.log(jnp.where(p > 0, p, 1)), -jnp.inf)


def draw(model, actor, obs, key):
    """Fixed action sample and differentiable joint log mass/density."""
    if model.discrete:
        if model.policy == "softmax":
            lp = jax.nn.log_softmax(model.apply(actor[0], obs))
        else:
            p = policy_probabilities(model, actor, obs)
            lp = jnp.where(p > 0, jnp.log(jnp.where(p > 0, p, 1)), -jnp.inf)
        a = random.categorical(key, lp, axis=-1).astype(jnp.int32)
        return a, jnp.take_along_axis(lp, a[..., None], -1)[..., 0]
    coords, scores = [], []
    for net, k in zip(actor, random.split(key, model.action_dim)):
        kc, ku = random.split(k)
        lp = _log_masses(model.apply(net, jnp.concatenate((obs, *coords), -1)), model.policy)
        b = random.categorical(kc, lp, axis=-1)
        u = random.uniform(ku, b.shape, dtype=obs.dtype)
        a = 2 * (b.astype(obs.dtype) + u) / model.bins - 1
        coords.append(jax.lax.stop_gradient(a[..., None]))
        scores.append(jnp.take_along_axis(lp, b[..., None], -1)[..., 0])
    return jnp.concatenate(coords, -1), (
        sum(scores) + model.action_dim * jnp.log(model.bins / 2))


def greedy(model, actor, obs):
    if model.discrete:
        return model.apply(actor[0], obs).argmax(-1).astype(jnp.int32)
    coords = []
    for net in actor:
        b = model.apply(net, jnp.concatenate((obs, *coords), -1)).argmax(-1)
        coords.append((2 * (b.astype(obs.dtype) + .5) / model.bins - 1)[..., None])
    return jnp.concatenate(coords, -1)


def all_distances(model, params, obs):
    h = model.apply(params.feature, obs)
    if model.critic == "direct":
        return h.max(-1, keepdims=True) - h
    return jnp.square(h - h.min(-1, keepdims=True))


def distance(model, params, obs, act):
    if model.discrete:
        return jnp.take_along_axis(all_distances(model, params, obs),
                                   act[..., None], -1)[..., 0]
    mu = jnp.tanh(model.apply(params.anchor, obs))
    ha = model.apply(params.feature, jnp.concatenate((obs, act), -1))
    hm = model.apply(params.feature, jnp.concatenate((obs, mu), -1))
    return jnp.square(ha - hm).sum(-1)


def score_cost(cost, lp):
    """Differentiate the sampled cost and the probability of its fixed draw."""
    # Unit-valued linear surrogate: identical value and first derivative
    # to exp(lp - stop_gradient(lp)), but NOT the same higher derivatives.
    return cost * (1. + (lp - jax.lax.stop_gradient(lp)))


def score_product(d1, d2, lp1, lp2):
    return score_cost(d1 * d2, lp1 + lp2)


def regret_cost(regret, gap):
    if gap == "linear":
        return regret
    if gap == "squared":
        return jnp.square(regret)
    raise ValueError(f"unknown regret gap: {gap}")


def _select(values, a):
    return jnp.take_along_axis(values, a[..., None], -1)[..., 0]


def draw_pair(model, actor, obs, key):
    """Two independent draws; preserve the reference per-draw PRNG streams."""
    if model.policy != "softmax":
        raise ValueError("simplex policies do not support double sampling mode")
    keys = random.split(key, 2)
    if model.discrete:
        lp = jax.nn.log_softmax(model.apply(actor[0], obs))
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
            lp = jax.nn.log_softmax(model.apply(net, obs))
            lp = jnp.broadcast_to(lp, (2, *lp.shape))
        else:
            ss = jnp.broadcast_to(obs, (2, *obs.shape))
            x = jnp.concatenate((ss, *coords), -1)
            lp = jax.nn.log_softmax(model.apply(net, x))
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
    mu = jnp.tanh(model.apply(params.anchor, obs))
    actions = jnp.stack((*actions, mu))
    # Factor the first affine layer across shared state and varying actions.
    # This changes floating-point summation order, not the mathematical map.
    w, bias = params.feature.affine[0]
    state_part = obs @ w[:model.obs_dim] + bias
    action_part = actions @ w[model.obs_dim:]
    h = networks.forward(params.feature, None, model.architecture,
                         first_affine=state_part + action_part)
    return jnp.square(h[:-1] - h[-1]).sum(-1)


def counterfactual_actions(model, actor, obs, prefix, key):
    """One conditional rollout per coordinate and bin, shape (dim,bins,B,dim).

    Branch i preserves the sampled prefix before i, forces its i-th bin with
    uniform within-bin jitter, and resamples all later coordinates conditioned
    on that intervention. The actor is evaluated only on already-branched
    prefixes. Unintervened prefixes are copied exactly, not independently drawn.
    """
    dim, bins = model.action_dim, model.bins
    batch = obs.shape[0]
    coords = []
    for i, (net, k) in enumerate(zip(actor, random.split(key, dim))):
        kc, ku, kf = random.split(k, 3)
        if i:
            ss = jnp.broadcast_to(obs, (i, bins, *obs.shape))
            x = jnp.concatenate((ss, *(c[:i] for c in coords)), -1)
            lp = _log_masses(model.apply(net, x), model.policy)
            chosen = random.categorical(kc, lp, axis=-1)
            u = random.uniform(ku, (i, bins, batch), dtype=obs.dtype)
            suffix = 2 * (chosen.astype(obs.dtype) + u) / bins - 1
        else:
            suffix = jnp.empty((0, bins, batch), obs.dtype)
        u = random.uniform(kf, (bins, batch), dtype=obs.dtype)
        forced = 2 * (jnp.arange(bins, dtype=obs.dtype)[:, None] + u) / bins - 1
        future = jnp.broadcast_to(prefix[:, i], (dim-i-1, bins, batch))
        coords.append(jnp.concatenate((suffix, forced[None], future), 0)[..., None])
    return jax.lax.stop_gradient(jnp.concatenate(coords, -1))


def continuous_simplex_correction(model, params, obs, prefix, key):
    """Raw-score surrogate for conditional projected expected squared regret.

    Conditional costs are estimated by one rollout per bin (including bins
    with zero policy mass). Projection is applied to the sampled cost vector.
    Hence the expected field is generally not the exact population projection.
    Only sampled prefixes receive updates; this is not a continuous AROSE proof.
    """
    fixed = jax.tree.map(jax.lax.stop_gradient, params)
    actions = counterfactual_actions(model, fixed.actor, obs, prefix, key)
    mu = jnp.tanh(model.apply(fixed.anchor, obs))
    w, bias = fixed.feature.affine[0]
    state_part = obs @ w[:model.obs_dim] + bias
    action_weights = w[model.obs_dim:]
    anchor = networks.forward(fixed.feature, None, model.architecture,
                              first_affine=state_part + mu @ action_weights)
    h = networks.forward(fixed.feature, None, model.architecture,
                         first_affine=state_part + actions @ action_weights)
    costs = jnp.square(jnp.square(h - anchor).sum(-1))  # (dim,bins,B)
    correction = jnp.zeros(obs.shape[0], obs.dtype)
    for i, net in enumerate(params.actor):
        x = jnp.concatenate((obs, prefix[:, :i]), -1)
        scores = model.apply(net, x)
        p = simplex.project(jax.lax.stop_gradient(scores))
        velocity = simplex.tangent(p, -costs[i].T)
        correction += ((scores - jax.lax.stop_gradient(scores))
                       * -jax.lax.stop_gradient(velocity)).sum(-1)
    return correction


def loss(model, params, batch, key, gamma, mode="double", *, detach_value=False,
         regret_gap="squared"):
    """Bellman residual + current-state gap; optional successor semi-gradient."""
    if regret_gap not in REGRET_GAPS:
        raise ValueError(f"unknown regret gap: {regret_gap}")
    if regret_gap == "linear" and mode not in ("single", "single-exact"):
        raise ValueError("linear regret requires single or single-exact mode")
    if model.policy != "softmax" and (
        mode != ("single-exact" if model.discrete else "single")
        or regret_gap != "squared" or detach_value
    ):
        raise ValueError("simplex policies require single-exact (discrete) or single (continuous), squared regret and full successor gradients")
    s, a, r, bootstrap, sn = batch
    if model.critic == "direct":
        q, qn = model.apply(params.feature, jnp.stack((s, sn)))
        vn = qn.max(-1)
        d = q.max(-1, keepdims=True) - q
        current_q = _select(q, a)
    else:
        v, vn = model.apply(params.value, jnp.stack((s, sn)))[..., 0]
    if detach_value:
        vn = jax.lax.stop_gradient(vn)
    if model.discrete:
        if model.critic != "direct":
            d = all_distances(model, params, s)
            da = _select(d, a)
        if mode == "exact":
            p = jax.nn.softmax(model.apply(params.actor[0], s))
            gap = jnp.square((p * d).sum(-1))
        elif mode == "single-exact":
            if model.policy == "softmax":
                p = jax.nn.softmax(model.apply(params.actor[0], s))
                gap = (p * regret_cost(d, regret_gap)).sum(-1)
            else:
                scores = model.apply(params.actor[0], s)
                rho = simplex.empirical_replay_prob(s, a, model.action_dim, d.dtype)
                gap = simplex.gap_surrogate(scores, d, rho, transfer=model.policy == "simplex-transfer")
        elif mode == "single":
            b, lp = draw(model, params.actor, s, key)
            gap = score_cost(regret_cost(_select(d, b), regret_gap), lp)
        elif mode == "double":
            b1, b2, lp1, lp2 = draw_pair(model, params.actor, s, key)
            gap = score_product(_select(d, b1), _select(d, b2), lp1, lp2)
        else:
            raise ValueError("unknown gap mode")
    else:
        if mode == "single":
            if model.policy == "simplex":
                draw_key, counterfactual_key = random.split(key)
                b, _ = draw(model, params.actor, s, draw_key)
                da, db = continuous_distances(model, params, s, (a, b))
                gap = db**2 + continuous_simplex_correction(
                    model, params, s, b, counterfactual_key)
            else:
                b, lp = draw(model, params.actor, s, key)
                da, db = continuous_distances(model, params, s, (a, b))
                gap = score_cost(regret_cost(db, regret_gap), lp)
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

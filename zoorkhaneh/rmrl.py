"""Current-state split anchored RMRL, independent of collection/replay."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple, get_args

import jax
import jax.numpy as jnp
from jax import random

from . import latent, networks, simplex

type Critic = Literal["anchored", "direct", "latent"]
type LossMode = Literal["double", "exact", "single", "single-exact"]
type RegretGap = Literal["squared", "linear"]
type Actor = tuple[networks.Weights, ...]

REGRET_GAPS = get_args(RegretGap.__value__)


@dataclass(frozen=True)
class Model:
    obs_dim: int
    action_dim: int
    discrete: bool
    hidden: tuple[int, ...] = (64, 64)
    bins: int = 16
    critic: Critic = "anchored"
    architecture: networks.Architecture = "silu"
    initializer: networks.Initializer = "native"
    feature_dim: int = 64
    policy: simplex.Policy = "softmax"
    hypotheses: int = 8
    latent_loss: latent.Loss = "evidence"
    evidence_beta: float = 1.0

    def __post_init__(self) -> None:
        if self.policy not in simplex.POLICIES:
            raise ValueError("unknown policy")
        if self.policy != "softmax" and not self.discrete:
            raise ValueError("simplex policies require discrete actions")
        if (
            self.architecture not in networks.ARCHITECTURES
            or self.initializer not in networks.INITIALIZERS
        ):
            raise ValueError("unknown architecture or initializer")
        if any(width < 1 for width in self.hidden) or self.feature_dim < 1:
            raise ValueError("network widths must be positive")
        if self.architecture in networks.RESIDUAL and (
            len(self.hidden) < 2 or len(set(self.hidden)) != 1
        ):
            raise ValueError(
                "residual networks require at least two equal hidden widths"
            )
        if self.architecture == "cnn" and not self.discrete:
            raise ValueError("cnn currently supports discrete actions only")
        if self.critic not in get_args(Critic.__value__):
            raise ValueError("unknown critic")
        if self.critic in ("direct", "latent") and not self.discrete:
            raise ValueError("direct/latent Q critics require discrete actions")
        if self.critic == "latent":
            if self.policy != "softmax":
                raise ValueError("latent Q induces its own policy; simplex is unsupported")
            latent.validate(self.hypotheses, self.latent_loss, self.evidence_beta)

    def apply(self, weights: networks.Weights, x: jax.Array) -> jax.Array:
        return networks.forward(weights, x, self.architecture)


class Params(NamedTuple):
    actor: Actor
    value: networks.Weights | tuple[()]
    feature: networks.Weights
    anchor: networks.Weights | tuple[()]


def init(model: Model, key: jax.Array) -> Params:
    def build(key: jax.Array, inputs: int, outputs: int) -> networks.Weights:
        return networks.init(
            key, (inputs, *model.hidden, outputs), model.architecture, model.initializer
        )

    if model.critic == "latent":
        # The publication payload is the critic itself; no independent actor.
        actor = latent.init(model, key)
        return Params(actor, (), networks.Weights((), ()), ())

    k1, k2, k3, k4 = random.split(key, 4)
    if model.discrete:
        actor = (build(k1, model.obs_dim, model.action_dim),)
        feature = build(k3, model.obs_dim, model.action_dim)
        anchor = ()
    else:
        actor = tuple(
            build(k, model.obs_dim + i, model.bins)
            for i, k in enumerate(random.split(k1, model.action_dim))
        )
        feature = build(k3, model.obs_dim + model.action_dim, model.feature_dim)
        anchor = build(k4, model.obs_dim, model.action_dim)
    value = () if model.critic == "direct" else build(k2, model.obs_dim, 1)
    return Params(actor, value, feature, anchor)


def policy_probabilities(model: Model, actor: Actor, obs: jax.Array) -> jax.Array:
    """Categorical masses for discrete policies (including exact zeros)."""
    if not model.discrete:
        raise ValueError("policy_probabilities requires discrete actions")
    if model.critic == "latent":
        return latent.probabilities(model, actor, obs)
    scores = model.apply(actor[0], obs)
    return (
        jax.nn.softmax(scores) if model.policy == "softmax" else simplex.project(scores)
    )


class PolicyDraw(NamedTuple):
    action: jax.Array
    log_prob: jax.Array


class PolicyDrawPair(NamedTuple):
    first_action: jax.Array
    second_action: jax.Array
    first_log_prob: jax.Array
    second_log_prob: jax.Array


def draw(
    model: Model,
    actor: Actor,
    obs: jax.Array,
    key: jax.Array,
) -> PolicyDraw:
    """Fixed action sample and differentiable joint log mass/density."""
    if model.critic == "latent":
        a, lp = latent.draw(model, actor, obs, key)
        return PolicyDraw(a, lp)
    if model.discrete:
        if model.policy == "softmax":
            lp = jax.nn.log_softmax(model.apply(actor[0], obs))
        else:
            p = policy_probabilities(model, actor, obs)
            positive = 0 < p
            lp = jnp.where(positive, jnp.log(jnp.where(positive, p, 1)), -jnp.inf)
        a = random.categorical(key, lp, axis=-1).astype(jnp.int32)
        return PolicyDraw(a, _select(lp, a))
    coords, scores = [], []
    for net, k in zip(actor, random.split(key, model.action_dim)):
        kc, ku = random.split(k)
        lp = jax.nn.log_softmax(model.apply(net, jnp.concatenate((obs, *coords), -1)))
        b = random.categorical(kc, lp, axis=-1)
        u = random.uniform(ku, b.shape, dtype=obs.dtype)
        a = 2 * (b.astype(obs.dtype) + u) / model.bins - 1
        coords.append(jax.lax.stop_gradient(a[..., None]))
        scores.append(_select(lp, b))
    return PolicyDraw(
        jnp.concatenate(coords, -1),
        sum(scores) + model.action_dim * jnp.log(model.bins / 2),
    )


def greedy(model: Model, actor: Actor, obs: jax.Array) -> jax.Array:
    if model.critic == "latent":
        return latent.mean_q(model, actor, obs).argmax(-1).astype(jnp.int32)
    if model.discrete:
        return model.apply(actor[0], obs).argmax(-1).astype(jnp.int32)
    coords = []
    for net in actor:
        b = model.apply(net, jnp.concatenate((obs, *coords), -1)).argmax(-1)
        coords.append((2 * (b.astype(obs.dtype) + 0.5) / model.bins - 1)[..., None])
    return jnp.concatenate(coords, -1)


def all_distances(model: Model, params: Params, obs: jax.Array) -> jax.Array:
    if model.critic == "latent":
        q = latent.mean_q(model, params.actor, obs)
        return q.max(-1, keepdims=True) - q
    h = model.apply(params.feature, obs)
    if model.critic == "direct":
        return h.max(-1, keepdims=True) - h
    return jnp.square(h - h.min(-1, keepdims=True))


def distance(model: Model, params: Params, obs: jax.Array, act: jax.Array) -> jax.Array:
    if model.discrete:
        return _select(all_distances(model, params, obs), act)
    anchor = params.anchor
    assert anchor
    mu = jnp.tanh(model.apply(anchor, obs))
    ha = model.apply(params.feature, jnp.concatenate((obs, act), -1))
    hm = model.apply(params.feature, jnp.concatenate((obs, mu), -1))
    return jnp.square(ha - hm).sum(-1)


def score_cost(cost: jax.Array, lp: jax.Array) -> jax.Array:
    """Differentiate the sampled cost and the probability of its fixed draw."""
    # Unit-valued linear surrogate: identical value and first derivative
    # to exp(lp - stop_gradient(lp)), but NOT the same higher derivatives.
    return cost * (1.0 + (lp - jax.lax.stop_gradient(lp)))


def score_product(
    d1: jax.Array,
    d2: jax.Array,
    lp1: jax.Array,
    lp2: jax.Array,
) -> jax.Array:
    return score_cost(d1 * d2, lp1 + lp2)


def regret_cost(regret: jax.Array, gap: str) -> jax.Array:
    if gap == "linear":
        return regret
    if gap == "squared":
        return jnp.square(regret)
    raise ValueError(f"unknown regret gap: {gap}")


def _select(values: jax.Array, a: jax.Array) -> jax.Array:
    return jnp.take_along_axis(values, a[..., None], -1)[..., 0]


def draw_pair(
    model: Model,
    actor: Actor,
    obs: jax.Array,
    key: jax.Array,
) -> PolicyDrawPair:
    """Two independent draws; preserve the reference per-draw PRNG streams."""
    if model.critic == "latent":
        k1, k2 = random.split(key)
        a, lp = draw(model, actor, obs, k1)
        b, lq = draw(model, actor, obs, k2)
        return PolicyDrawPair(a, b, lp, lq)
    if model.policy != "softmax":
        raise ValueError("simplex policies use exact action expectations")
    keys = random.split(key, 2)
    if model.discrete:
        lp = jax.nn.log_softmax(model.apply(actor[0], obs))
        a = jax.vmap(lambda k: random.categorical(k, lp, axis=-1))(keys)
        a = a.astype(jnp.int32)
        scores = jax.vmap(lambda x: _select(lp, x))(a)
        return PolicyDrawPair(a[0], a[1], scores[0], scores[1])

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
        u = jax.vmap(
            lambda k, shape=b.shape[1:]: random.uniform(k, shape, dtype=obs.dtype)
        )(ku)
        a = 2 * (b.astype(obs.dtype) + u) / model.bins - 1
        coords.append(jax.lax.stop_gradient(a[..., None]))
        scores.append(_select(lp, b))
    a = jnp.concatenate(coords, -1)
    lp = sum(scores) + model.action_dim * jnp.log(model.bins / 2)
    return PolicyDrawPair(a[0], a[1], lp[0], lp[1])


def continuous_distances(
    model: Model,
    params: Params,
    obs: jax.Array,
    actions: Sequence[jax.Array],
) -> jax.Array:
    """Evaluate the anchor once and batch all feature evaluations."""
    anchor = params.anchor
    assert anchor
    mu = jnp.tanh(model.apply(anchor, obs))
    # Factor the first affine layer across shared state and varying actions.
    # This changes floating-point summation order, not the mathematical map.
    w, bias = params.feature.affine[0]
    state_part = obs @ w[: model.obs_dim] + bias
    action_part = jnp.stack((*actions, mu)) @ w[model.obs_dim :]
    h = networks.forward(
        params.feature, None, model.architecture, first_affine=state_part + action_part
    )
    return jnp.square(h[:-1] - h[-1]).sum(-1)


def loss(
    model: Model,
    params: Params,
    batch: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    key: jax.Array,
    gamma: float,
    mode: str = "double",
    *,
    detach_value: bool = False,
    regret_gap: str = "squared",
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Bellman residual + current-state gap; optional successor semi-gradient."""
    if model.critic == "latent":
        return latent.loss(model, params.actor, batch, gamma, detach_value=detach_value)
    if regret_gap not in REGRET_GAPS:
        raise ValueError(f"unknown regret gap: {regret_gap}")
    if regret_gap == "linear" and mode not in ("single", "single-exact"):
        raise ValueError("linear regret requires single or single-exact mode")
    if model.policy != "softmax" and (
        mode != "single-exact" or regret_gap != "squared" or detach_value
    ):
        raise ValueError(
            "simplex policies require single-exact, squared regret and full successor gradients"
        )
    s, a, r, bootstrap, sn = batch
    metrics: dict[str, jax.Array] = {}
    if model.critic == "direct":
        q, qn = model.apply(params.feature, jnp.stack((s, sn)))
        vn = qn.max(-1)
        d = q.max(-1, keepdims=True) - q
        current_q = _select(q, a)
    else:
        value = params.value
        assert value
        v, vn = model.apply(value, jnp.stack((s, sn)))[..., 0]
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
                transfer = model.policy == "simplex-transfer"
                gap = simplex.gap_surrogate(scores, d, rho, transfer=transfer)
                if transfer:
                    metrics["replay_multi_action_rate"] = (1 < (0 < rho).sum(-1)).mean()
        elif mode == "single":
            sample = draw(model, params.actor, s, key)
            gap = score_cost(
                regret_cost(_select(d, sample.action), regret_gap), sample.log_prob
            )
        elif mode == "double":
            pair = draw_pair(model, params.actor, s, key)
            gap = score_product(
                _select(d, pair.first_action),
                _select(d, pair.second_action),
                pair.first_log_prob,
                pair.second_log_prob,
            )
        else:
            raise ValueError("unknown gap mode")
    else:
        if mode == "single":
            sample = draw(model, params.actor, s, key)
            da, db = continuous_distances(model, params, s, (a, sample.action))
            gap = score_cost(regret_cost(db, regret_gap), sample.log_prob)
        elif mode == "double":
            pair = draw_pair(model, params.actor, s, key)
            da, d1, d2 = continuous_distances(
                model, params, s, (a, pair.first_action, pair.second_action)
            )
            gap = score_product(d1, d2, pair.first_log_prob, pair.second_log_prob)
        else:
            raise ValueError("continuous actions require single or double mode")
    target = r + gamma * jnp.where(bootstrap, vn, 0.0)
    e = target - current_q if model.critic == "direct" else target - v + da
    bellman = jnp.square(e).mean()
    actor_gap = gap.mean()
    total = bellman + actor_gap
    return total, dict(
        metrics, loss=total, bellman_loss=bellman, actor_gap_loss=actor_gap
    )

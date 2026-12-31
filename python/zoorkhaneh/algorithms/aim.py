"""Attentive interpolation of Bellman targets on a finite replay context."""

from dataclasses import dataclass, field, replace
from typing import Literal, NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import lax, random

from ..experience import TemporalBatch

type Kernel = Literal["gaussian", "spherical"]


class Encoder[Obs](Protocol):
    @property
    def embed_dim(self) -> int: ...

    def encode(self, obs: Obs, /) -> jax.Array: ...


class Rows(NamedTuple):
    source: object
    successor: object
    action: jax.Array
    reward: jax.Array
    valid: jax.Array
    bootstrap: jax.Array


def transitions(batch: TemporalBatch) -> Rows:
    """Flatten actual edges only. Invalid padding must not enter either encoder."""
    valid = batch.valid.reshape(-1)
    bootstrap = valid & batch.bootstrap.reshape(-1)

    def nodes(x, section, mask):
        flat = x[:, section].reshape((-1, *x.shape[2:]))
        return jnp.where(mask.reshape((-1,) + (1,) * (flat.ndim - 1)), flat, 0)

    return Rows(
        jax.tree.map(lambda x: nodes(x, slice(None, -1), valid), batch.obs),
        jax.tree.map(lambda x: nodes(x, slice(1, None), bootstrap), batch.obs),
        jnp.where(valid, batch.act.reshape(-1), 0),
        jnp.where(valid, batch.reward.reshape(-1), 0.0),
        valid,
        bootstrap,
    )


def norm(x):
    # The origin has no direction. Use zero subgradient there.
    sq = jnp.sum(jnp.square(x), axis=-1, keepdims=True)
    return jnp.where(sq > 0, jnp.sqrt(jnp.where(sq > 0, sq, 1)), 0.0)


def affinity(query, keys, kernel: Kernel):
    """Absolute weights relative to one prior observation. Never row-softmax."""
    if kernel == "spherical":
        lengths = norm(keys)
        scores = query @ (keys / jnp.where(lengths > 0, lengths, 1)).T - norm(query)
    elif kernel == "gaussian":
        scores = (
            2 * (query @ keys.T)
            - jnp.sum(query**2, -1, keepdims=True)
            - jnp.sum(keys**2, -1)
        )
    else:
        raise ValueError(f"unknown AIM kernel {kernel}")
    return jnp.exp(jnp.minimum(scores, 0.0))


class Evidence(NamedTuple):
    keys: jax.Array
    action: jax.Array
    valid: jax.Array
    target: jax.Array
    low: jax.Array
    high: jax.Array


def backup_system(rows, keys, following, arms, p, kernel):
    """Normalize on the invariant interval of all sampled affine return maps."""
    stop = jnp.where(rows.bootstrap, p, 1.0)
    fixed = rows.reward / stop
    low, high = jnp.minimum(fixed.min(), 0), jnp.maximum(fixed.max(), 0)
    width = jnp.where(high > low, high - low, 1.0)
    base = jnp.where(rows.valid, (rows.reward - stop * low) / width, 0.0)
    indicator = jax.nn.one_hot(rows.action, arms)
    w = affinity(following, keys, kernel) * rows.valid[None, :]
    # The prior at the floor contributes zero to the normalized numerator.
    denominator = w @ indicator + 1.0 / arms
    return base, 1.0 - stop, w, indicator, denominator, low, high


def solve(rows, keys, following, arms, p, kernel):
    """Howard iteration. Solve only the greedy N by N system, never an N by A by N tensor."""
    base, beta, w, indicator, den, low, high = backup_system(
        rows, keys, following, arms, p, kernel
    )
    n = len(base)
    row = jnp.arange(n)

    def improve(y):
        q = (w @ (indicator * y[:, None])) / den
        best = jnp.argmax(q, axis=1)
        rhs = base + beta * q[row, best]
        return best, jnp.max(jnp.abs(rhs - y))

    def evaluate(carry):
        _, best, _, _, it = carry
        keep = best[:, None] == rows.action[None, :]
        m = w * keep * (beta / den[row, best])[:, None]
        y = jnp.linalg.solve(jnp.eye(n, dtype=w.dtype) - m, base)
        new, residual = improve(y)
        return y, new, residual, jnp.any((new != best) & rows.bootstrap), it + 1

    # A numerical guard also protects against cycling on float32 ties.
    eps = jnp.finfo(w.dtype).eps

    def pending(carry):
        _, _, residual, changed, it = carry
        return changed & (residual > eps) & (it < n + 1)

    best, error = improve(base)
    y, _, _, _, steps = lax.while_loop(pending, evaluate, (base, best, error, True, 0))
    y = jnp.clip(y, 0, 1)
    _, residual = improve(y)
    return Evidence(keys, rows.action, rows.valid, y, low, high), residual, steps


def leave_one_out(keys, rows, y, arms, kernel):
    """Expected joint log loss of the logged action and a fractional Bernoulli outcome."""
    other = ~jnp.eye(len(y), dtype=bool) & rows.valid[None, :]
    w = jnp.where(other, affinity(keys, keys, kernel), 0.0)
    matching = w * (rows.action[:, None] == rows.action[None, :])
    prior = 0.5 / arms
    positive = matching @ y + prior
    negative = matching @ (1.0 - y) + prior
    log_total = jnp.log1p(w.sum(axis=1))
    action_loss = log_total - jnp.log(positive + negative)
    joint = log_total - y * jnp.log(positive) - (1.0 - y) * jnp.log(negative)

    def mean(v):
        return jnp.where(rows.valid, v, 0.0).sum() / jnp.maximum(rows.valid.sum(), 1)

    return mean(joint), mean(action_loss)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class AIMPolicy[Obs]:
    encoder: Encoder[Obs]
    evidence: Evidence
    num_actions: int = field(metadata={"static": True})
    p: float = field(metadata={"static": True})
    kernel: Kernel = field(metadata={"static": True})

    @classmethod
    def create(cls, encoder, num_actions, *, p, context_size, kernel: Kernel):
        if not 0 < p <= 1:
            raise ValueError("AIM requires a positive discount probability p in (0, 1]")
        if context_size < 1 or num_actions < 1:
            raise ValueError("context size and number of actions must be positive")
        table = Evidence(
            jnp.zeros((context_size, encoder.embed_dim), jnp.float32),
            jnp.zeros(context_size, jnp.int32),
            jnp.zeros(context_size, bool),
            jnp.zeros(context_size, jnp.float32),
            jnp.float32(0),
            jnp.float32(0),
        )
        return cls(encoder, table, num_actions, float(p), kernel)

    def condition(self, rows):
        if rows.action.shape != self.evidence.action.shape:
            raise ValueError("the sample must match the AIM context size")
        z = jax.vmap(self.encoder.encode)(rows.source)
        zp = jax.vmap(self.encoder.encode)(rows.successor)
        table, error, steps = solve(rows, z, zp, self.num_actions, self.p, self.kernel)
        return replace(self, evidence=table), error, steps

    def statistics(self, obs):
        table = self.evidence
        weights = (
            affinity(self.encoder.encode(obs), table.keys, self.kernel) * table.valid
        )
        # One scatter per row. The actor stores neither the replay nor a dense solver matrix.
        accum = jnp.stack((weights, weights * table.target), axis=1)
        counts, sums = jax.ops.segment_sum(accum, table.action, self.num_actions).T
        return counts, sums

    def decision(self, obs):
        c, s = self.statistics(obs)
        t = self.evidence
        q = s / (c + 1.0 / self.num_actions)
        best = jnp.argmax(jnp.where(q == q.max(), c, -1)).astype(jnp.int32)
        return t.low + (t.high - t.low) * q, best

    def values(self, obs):
        return self.decision(obs)[0]

    def regrets(self, obs):
        q = self.values(obs)
        return q.max() - q

    def greedy(self, obs):
        return self.decision(obs)[1]

    def explore(self, obs, key):
        """Collection only. Draw the missing prior outcome, independently for each arm."""
        c, s = self.statistics(obs)
        prior = random.uniform(key, (self.num_actions,))
        return (s + prior / self.num_actions) / (c + 1.0 / self.num_actions)

    def initial_latent(self, key):
        return key

    def action_values(self, obs, key):
        key, draw = random.split(key)
        return self.explore(obs, draw), key

    def sample_batch(self, obs, key):
        keys = random.split(key, len(jax.tree.leaves(obs)[0]))
        return jax.vmap(self.explore)(obs, keys).argmax(-1)

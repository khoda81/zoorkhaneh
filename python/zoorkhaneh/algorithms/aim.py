"""Noise-free Gaussian interpolation of Bellman equations on replay windows.

Q = m + F w + sqrt(D) u, where w is shared across windows and u is independent
per (replay node, action). Consecutive equations share exactly the same u when
they meet at the same action. Neither latent is observation noise.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular

from ..engine import replay
from ..experience import TemporalBatch
from .discrete import ActionHead, GaussianPolicy


class Prior(NamedTuple):
    mean: jax.Array  # [..., action]
    features: jax.Array  # [..., action, rank]
    variance: jax.Array  # [..., action], positive diagonal of D


class Head(ActionHead, Protocol):
    def prior(self, embedding: jax.Array) -> Prior: ...


class Posterior(NamedTuple):
    """Distribution of w given all valid equations, in sampling form."""

    mean: jax.Array
    scale: jax.Array  # Cov(w | G) = scale @ scale.T

    @classmethod
    def empty(cls, rank: int):
        return cls(jnp.zeros(rank, jnp.float32), jnp.eye(rank, dtype=jnp.float32))


class Prediction(NamedTuple):
    mean: jax.Array
    variance: jax.Array
    nll: jax.Array


def _tridiagonal(diag, upper, rhs):
    """Diagonal of B^-1 and B^-1 @ rhs. One scan over time in each direction."""
    # B is block diagonal across windows. Each last upper entry is zero.
    zero = (jnp.zeros_like(diag[0]), jnp.zeros_like(rhs[0]))

    def eliminate(carry, row):
        next_var, next_mean = carry
        a, b, y = row
        v = 1 / (a - b * b * next_var)
        pair = v, v * (y - b * next_mean)
        return pair, pair

    def substitute(carry, row):
        prev_var, prev_mean = carry
        v, z, lower = row
        w = -v * lower
        pair = v + w * w * prev_var, z + w * prev_mean
        return pair, pair

    _, (v, z) = lax.scan(eliminate, zero, (diag, upper, rhs), reverse=True)
    return lax.scan(substitute, zero, (v, z, jnp.roll(upper, 1)))[1]


class Equations(NamedTuple):
    """H K H.T = B + U U.T with tridiagonal blocks B and U = H F."""

    residual: jax.Array  # G - H m, shape [batch, time]
    features: jax.Array  # U, shape [batch, time, rank]
    diag: jax.Array
    upper: jax.Array
    bootstrap_action: jax.Array

    def solve(self, rhs):
        return jax.vmap(_tridiagonal)(self.diag, self.upper, rhs)

    def factor(self):
        """Woodbury reduction. No matrix indexed by pairs of replay edges."""
        rhs = jnp.concatenate((self.residual[..., None], self.features), axis=-1)
        diag, solved = self.solve(rhs)
        rank = self.features.shape[-1]
        U = self.features.reshape(-1, rank)
        V = solved[..., 1:].reshape(-1, rank)  # B^-1 U
        eye = jnp.eye(rank, dtype=U.dtype)
        L = jnp.linalg.cholesky(eye + U.T @ V)
        scale = solve_triangular(L.T, eye, lower=False)
        base = solved[..., 0]
        mean = scale @ (scale.T @ (U.T @ base.ravel()))
        return Posterior(mean, scale), diag, base, V

    def predict(self, batch: TemporalBatch) -> Prediction:
        """All single-equation masks at once. P = (H K H.T)^-1."""
        posterior, diag, base, V = self.factor()
        shape = self.residual.shape
        # P = B^-1 - V Cov(w | G) V.T. Only diag(P) and P @ residual matter.
        precision = diag - jnp.square(V @ posterior.scale).sum(-1).reshape(shape)
        alpha = base - (V @ posterior.mean).reshape(shape)
        variance = 1 / precision
        mean = batch.reward - alpha * variance  # own reward cancels analytically
        nll = 0.5 * (jnp.log(2 * jnp.pi) - jnp.log(precision) + alpha**2 * variance)
        return Prediction(
            *(jnp.where(batch.valid, x, 0) for x in (mean, variance, nll))
        )


def _take(x, action):
    return jnp.take_along_axis(x, action[..., None], axis=-1)[..., 0]


def _difference(x, batch, successor, p):
    taken = _take(x[:, :-1], jnp.where(batch.valid, batch.act, 0))
    # Preserve the small correction when 1 - p rounds to one in float32.
    future = jnp.where(batch.bootstrap & (p != 1), _take(x[:, 1:], successor), 0)
    return jnp.where(batch.valid, (taken - future) + p * future, 0)


def equations(prior: Prior, batch: TemporalBatch, p: float) -> Equations:
    """Freeze the greedy prior-mean policy for all masks of this solve.

    One coordinate per replay node and action, including live tail nodes.
    A terminal or a change from the recorded action breaks the diagonal link.
    """
    dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    mean, F, var = jax.tree.map(lambda x: x.astype(dtype), prior)
    valid = batch.valid
    g = jnp.where(batch.bootstrap & valid, jnp.asarray(1 - p, dtype), 0)
    successor = jnp.argmax(mean[:, 1:], axis=-1)
    residual = jnp.where(batch.valid, batch.reward, 0) - _difference(
        mean, batch, successor, p
    )
    U = jax.vmap(_difference, in_axes=(-1, None, None, None), out_axes=-1)(
        F, batch, successor, p
    )
    start_var = _take(var[:, :-1], jnp.where(valid, batch.act, 0))
    end_var = _take(var[:, 1:], successor)
    # Padding is an isolated unit row with zero RHS and zero loss.
    diag = jnp.where(valid, start_var + g**2 * end_var, 1)
    same = valid[:, 1:] & (successor[:, :-1] == batch.act[:, 1:])
    upper = jnp.where(jnp.pad(same, ((0, 0), (0, 1))), -g * end_var, 0)
    return Equations(residual, U, diag, upper, successor)


def sample_context(prior: Prior, batch: TemporalBatch, p: float, key: jax.Array):
    """Joint conditional draw on the replay nodes, including exact recorded Qs.

    First sample w | G. Given w, project a prior draw of the local variables
    onto H Q = G using D H.T B^-1. Useful for verifying the fitted constraints.
    """
    eq = equations(prior, batch, p)
    posterior = eq.factor()[0]
    kw, ku = jax.random.split(key)
    w = posterior.mean + posterior.scale @ jax.random.normal(
        kw, posterior.mean.shape, posterior.mean.dtype
    )
    local = jnp.sqrt(prior.variance) * jax.random.normal(ku, prior.mean.shape, w.dtype)
    g = jnp.where(batch.valid & batch.bootstrap, jnp.asarray(1 - p, w.dtype), 0)
    noise = _difference(local, batch, eq.bootstrap_action, p)
    rhs = eq.residual - eq.features @ w - noise
    beta = eq.solve(rhs[..., None])[1][..., 0]
    b, t = jnp.indices(batch.act.shape)
    correction = jnp.zeros_like(local)
    correction = correction.at[b, t, jnp.where(batch.valid, batch.act, 0)].add(beta)
    correction = correction.at[b, t + 1, eq.bootstrap_action].add(-g * beta)
    return prior.mean + prior.features @ w + local + prior.variance * correction


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class AIMPolicy[Obs](GaussianPolicy[Obs, Head]):
    """Train a joint prior with leave-one-equation-out predictive log loss."""

    posterior: Posterior
    sample_replay = staticmethod(replay.sample_disjoint)

    @property
    def latent_dim(self) -> int:
        return len(self.posterior.mean) + self.num_actions

    def partition(self):
        def bind(weights):
            encoder, decoder = weights
            return replace(self, encoder=encoder, decoder=decoder)

        return (self.encoder, self.decoder), bind

    def prior(self, obs: Obs) -> Prior:
        return self.decoder.prior(self.encoder.encode(obs))

    def window_prior(self, batch: TemporalBatch[Obs]) -> Prior:
        # Never pass stale padding or a terminal's unused reset through the model.
        used = jnp.pad(batch.valid, ((0, 0), (0, 1))) | jnp.pad(
            batch.valid & batch.bootstrap, ((0, 0), (1, 0))
        )

        def clean(x):
            mask = used.reshape(used.shape + (1,) * (x.ndim - used.ndim))
            return jnp.where(mask, x, 0)

        return jax.vmap(jax.vmap(self.prior))(jax.tree.map(clean, batch.obs))

    def predict(self, batch: TemporalBatch[Obs]) -> Prediction:
        return equations(self.window_prior(batch), batch, self.p).predict(batch)

    def loss(self, batch: TemporalBatch[Obs], rng_key: jax.Array) -> jax.Array:
        return self.predict(batch).nll.sum() / jnp.maximum(batch.valid.sum(), 1)

    def reset_context(self):
        return replace(self, posterior=Posterior.empty(len(self.posterior.mean)))

    def after_update(self, batch: TemporalBatch[Obs]):
        # Refresh the compact actor with the UPDATED encoder. Never feed this
        # posterior back into the next loss, which would expose held-out rewards.
        posterior = equations(self.window_prior(batch), batch, self.p).factor()[0]
        return replace(
            self, posterior=jax.tree.map(lambda x: x.astype(jnp.float32), posterior)
        )

    def values_at(self, obs: Obs, latent: jax.Array) -> jax.Array:
        """One joint posterior draw at a new node. A zero latent gives its mean."""
        assert latent.shape == (self.latent_dim,)
        mean, F, var = self.prior(obs)
        rank = len(self.posterior.mean)
        w = self.posterior.mean + self.posterior.scale @ latent[:rank]
        return mean + F @ w + jnp.sqrt(var) * latent[rank:]

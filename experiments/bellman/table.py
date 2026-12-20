"""CartPole tied replay table. The indexed context is fixed across actor snapshots."""

from functools import cache
from typing import NamedTuple

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.models.layers import DenseDecoder, IdentityEncoder

# TODO: Rank should not be a fixed global integer...
RANK = 16


@cache
def context():
    """Complete unit-reward episodes. Source i bootstraps at i+1 unless terminal."""
    rng = np.random.default_rng(42)
    env = gym.make("CartPole-v1")
    rows = []
    try:
        for i in range(8):
            obs, _ = env.reset(seed=30000 + i)
            while True:
                a = int(rng.integers(2))
                nxt, r, terminal, timeout, _ = env.step(a)
                if r != 1 or (timeout and not terminal):
                    raise ValueError("Expected complete unit-reward CartPole episodes")
                rows.append((obs, a, terminal))
                if terminal:
                    break
                obs = nxt
    finally:
        env.close()
    states, actions, ends = zip(*rows, strict=True)
    return np.stack(states), np.asarray(actions, np.int32), np.asarray(ends)


def solve(base, slopes, alpha, action, terminal, p):
    """Solve y = c + H u, u = beta.T (y - raw), for a binary-action context."""
    n = len(action)
    rows = jnp.arange(n)
    raw = base[rows, action]
    beta = jax.nn.softmax(raw[:, None] * slopes, axis=0)
    other = 1 - action
    free = base[rows, other]
    weights = alpha[rows, other]
    # Exit distances are 1..n. Compute the unit-reward sums in host float64.
    distance = np.arange(1, n + 1)
    log_gain = distance * (np.log1p(-p) if p != 1 else -np.inf)
    returns = jnp.asarray(distance if p == 0 else -np.expm1(log_gain) / p, jnp.float32)
    discounts = jnp.asarray(np.exp(log_gain), jnp.float32)

    def evaluate(take_free):
        # e is the first edge whose successor is free, or a terminal edge.
        exit_here = terminal | jnp.roll(take_free, -1)
        e = lax.cummin(jnp.where(exit_here, rows, n), reverse=True)
        index = e - rows  # distance minus one
        successor = (e + 1) % n
        gain = jnp.where(terminal[e], 0.0, discounts[index])
        c = returns[index] + gain * free[successor]
        h = gain[:, None] * weights[successor]
        u = jnp.linalg.solve(jnp.eye(len(slopes)) - beta.T @ h, beta.T @ (c - raw))
        return c + h @ u, free + weights @ u

    def improve(state):
        _, policy, count = state
        y, alternative = evaluate(policy)
        # A rounded near-tie can flip on every solve. Only switch for an
        # improvement above the rounding scale of the two action values.
        scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(y), jnp.abs(alternative)))
        tolerance = 8 * jnp.finfo(y.dtype).eps * scale
        advantage = jnp.where(policy, y - alternative, alternative - y)
        return policy, policy ^ (tolerance < advantage), count + 1

    initial = raw < free
    previous, policy, _ = lax.while_loop(
        lambda state: (state[2] < 64) & jnp.any(state[0] != state[1]),
        improve,
        (~initial, initial, 0),
    )
    # Only the final affine system participates in backpropagation.
    y, alternative = evaluate(policy)
    q = jnp.zeros_like(base).at[rows, action].set(y).at[rows, other].set(alternative)
    q = jnp.where(jnp.all(previous == policy), q, jnp.nan)
    return q, beta.T @ q[rows, action]


# TODO: Give the decoder its own continuously updated replay buffer, separate
# from trainer replay. Its insertion rule can also freeze the current contents.
class TableDecoder(NamedTuple):
    base: jax.Array
    slopes: jax.Array
    query: DenseDecoder

    @property
    def input_dim(self) -> int:
        return self.query.input_dim

    @property
    def num_actions(self) -> int:
        return self.base.shape[1]

    def decode(self, query: jax.Array, *, p: float) -> jax.Array:
        observations, actions, terminal = context()
        states = jnp.asarray(observations)
        # This fixed CartPole experiment uses the identity encoder.
        embedding, latent = jnp.split(query, [states.shape[1]])
        # A batched empty latent would replicate the same solve across windows.
        if not latent.size:
            latent = jnp.empty((0,), dtype=embedding.dtype)

        def weights(obs):
            logits = self.query.decode(jnp.concatenate((obs, latent)), p=p)
            return jax.nn.softmax(logits.reshape(2, RANK), axis=-1)

        table, pooled = solve(
            self.base, self.slopes, jax.vmap(weights)(states),
            jnp.asarray(actions), jnp.asarray(terminal), p,
        )
        matches = jnp.all(states == embedding, axis=1)
        return jnp.where(
            matches.any(), table[matches.argmax()], weights(embedding) @ pooled
        )


def make_policy(key, observation_space, num_actions, *, p, latent_dim=0):
    assert len(observation_space.shape) == 1, f"{observation_space.shape=}"
    obs_dim, = observation_space.shape

    _, decoder_key = random.split(key)
    base_key, query_key = random.split(decoder_key)
    encoder = IdentityEncoder(obs_dim)
    decoder = TableDecoder(
        random.normal(base_key, (len(context()[0]), num_actions)),
        jnp.linspace(-1.0, 1.0, RANK),
        DenseDecoder.create(query_key, encoder.embed_dim + latent_dim, (64, 64), num_actions * RANK),
    )
    return DiscretePolicy(encoder, decoder, p)

"""CartPole tied replay table. The indexed context is fixed across actor snapshots."""

from dataclasses import dataclass

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.models.layers import DenseDecoder, IdentityEncoder

# TODO: Rank should not be a fixed global integer...
RANK = 16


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
@dataclass(frozen=True, eq=False)
class TableDecoder:
    query: DenseDecoder
    states: np.ndarray
    actions: np.ndarray
    terminal: np.ndarray

    @property
    def input_dim(self):
        return self.query.input_dim

    def init(self, key):
        p_key, query_key = random.split(key)
        return (
            random.normal(p_key, (len(self.states), 2)),
            jnp.linspace(-1.0, 1.0, RANK),
            self.query.init(query_key),
        )

    def apply(self, params, embedding, latent, *, p):
        base, slopes, query = params
        states = jnp.asarray(self.states)
        # A batched empty latent would replicate the same solve across windows.
        if not latent.size:
            latent = jnp.empty((0,), dtype=embedding.dtype)

        def weights(obs):
            logits = self.query.apply(query, obs, latent, p=p)
            return jax.nn.softmax(logits.reshape(2, RANK), axis=-1)

        table, pooled = solve(
            base,
            slopes,
            jax.vmap(weights)(states),
            jnp.asarray(self.actions),
            jnp.asarray(self.terminal),
            p,
        )
        matches = jnp.all(states == embedding, axis=1)
        return jnp.where(
            matches.any(), table[matches.argmax()], weights(embedding) @ pooled
        )


def make_policy(observation_space, num_actions, *, p, latent_dim=0):
    if observation_space.shape != (4,) or num_actions != 2:
        raise ValueError("Expected CartPole-v1")
    return DiscretePolicy.create(
        num_actions,
        IdentityEncoder((4,)),
        lambda features, actions: TableDecoder(
            DenseDecoder((64, 64), features, actions * RANK), *context()
        ),
        p=p, latent_dim=latent_dim,
    )

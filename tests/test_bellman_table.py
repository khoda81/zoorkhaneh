"""Numerical checks for the CartPole experiment using the actual policy API."""

from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from zoorkhaneh.experience import LINKED, TemporalBatch


@pytest.mark.parametrize("latent_dim", [0, 1])
def test_context_and_query(monkeypatch, latent_dim):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.bellman.table import make_policy

    p = 0.1

    policy = make_policy(
        gym.spaces.Box(-1, 1, (4,)), 2, p=p, latent_dim=latent_dim
    )
    params = policy.init(jax.random.key(42))
    decoder = policy.decoder
    obs = jnp.asarray(decoder.states)
    latent = jnp.full((latent_dim,), 0.75)
    read = jax.jit(jax.vmap(policy.action_values, in_axes=(None, 0, None)))
    q = np.asarray(read(params, obs, latent))
    ids = np.arange(len(obs))
    action = decoder.actions
    observed = q[ids, action]
    target = 1 + (1 - p) * np.where(decoder.terminal, 0.0, np.roll(q.max(1), -1))
    np.testing.assert_allclose(observed, target, atol=3e-5, rtol=0)

    base, slopes, query = params.decoder
    beta = jax.nn.softmax(base[ids, action, None] * slopes, axis=0)

    def alpha(x):
        return jax.nn.softmax(
            decoder.query.apply(query, x, latent, p=p).reshape(2, -1), -1
        )

    delta = observed - base[ids, action]
    free = base + jax.vmap(alpha)(obs) @ (beta.T @ delta)
    np.testing.assert_allclose(q[ids, 1 - action], free[ids, 1 - action], atol=5e-5)
    x = jnp.array([0.04, -0.03, 0.02, -0.01])
    prediction = read(params, x[None], latent)[0]
    np.testing.assert_allclose(prediction, alpha(x) @ (beta.T @ observed), atol=3e-5)
    if latent_dim:
        assert not np.allclose(prediction, read(params, x[None], -latent)[0])

    batch = TemporalBatch(
        jnp.stack([x, -x])[None],
        jnp.zeros((1, 1), jnp.int32),
        jnp.ones((1, 1)),
        jnp.full((1, 1), LINKED),
    )
    gradients = jax.jit(jax.grad(policy.loss))(params, batch, jax.random.key(11))
    for group in gradients.decoder:
        norm = sum(float(jnp.linalg.norm(g)) for g in jax.tree.leaves(group))
        assert np.isfinite(norm) and 0 < norm


def test_near_ties_do_not_cycle(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.bellman.table import solve

    # Row 1 is terminal for action zero. Its other action differs by a few
    # float32 ulps, and strict policy changes used to oscillate.
    base = jnp.array([[-1.3226997, -0.9972468], [0.39977422, -0.95646274]])
    q, _ = jax.jit(solve, static_argnames="p")(
        base,
        jnp.zeros(1),
        jnp.ones((2, 2, 1)),
        jnp.zeros(2, jnp.int32),
        jnp.array([False, True]),
        p=0.01,
    )
    np.testing.assert_allclose(q[:, 0], [1.99, 1.0], atol=1e-6)


@pytest.mark.parametrize("p", [0.0, 1e-20, 1e-12, 0.2, 1.0])
def test_unit_reward_returns_at_discount_boundaries(monkeypatch, p):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.bellman.table import solve

    # Start at the exact recorded values so the free action stays at zero.
    keep = 1 - p
    expected = jnp.array([1 + keep + keep**2, 1 + keep, 1.0])
    q, _ = solve(
        jnp.stack([expected, jnp.zeros(3)], axis=1),
        jnp.zeros(1),
        jnp.ones((3, 2, 1)),
        jnp.zeros(3, jnp.int32),
        jnp.array([False, False, True]),
        p,
    )
    np.testing.assert_allclose(q[:, 0], expected, atol=1e-6)

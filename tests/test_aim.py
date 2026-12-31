"""Small independent references for the empirical Bellman map and encoder objective."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from zoorkhaneh.algorithms.aim import AIMPolicy, affinity, leave_one_out, transitions
from zoorkhaneh.engine import replay
from zoorkhaneh.experience import EMPTY, LINKED, TERMINAL, TemporalBatch
from zoorkhaneh.models.layers import IdentityEncoder


def logged(rewards):
    return transitions(
        TemporalBatch(
            jnp.array(
                [
                    [[1.0, 0.0], [0.0, 1.0]],
                    [[1.0, 0.0], [0.0, -1.0]],
                    [[0.0, 1.0], [1.0, 0.0]],
                    [[0.0, -1.0], [1.0, 0.0]],
                    [[1.0, 0.0], [0.0, 1.0]],
                    [[jnp.nan, 0.0], [0.0, jnp.nan]],
                ],
                dtype=jnp.float32,
            ),
            jnp.array([[0], [1], [0], [1], [0], [999]], dtype=jnp.int32),
            jnp.array([*rewards, jnp.nan], dtype=jnp.float32)[:, None],
            jnp.array(
                [LINKED, LINKED, TERMINAL, TERMINAL, LINKED, EMPTY], dtype=jnp.uint8
            )[:, None],
        )
    )


def policy(kernel, p):
    return AIMPolicy.create(IdentityEncoder(2), 3, p=p, context_size=6, kernel=kernel)


@pytest.mark.parametrize("kernel", ["gaussian", "spherical"])
@pytest.mark.parametrize("p", [1.0, 0.25, 0.0033])
def test_solve_against_independent_raw_return_iteration(kernel, p):
    rows = logged([-0.1, 0.2, 1, -2, 0.5])
    actor, error, _ = jax.jit(AIMPolicy.condition)(policy(kernel, p), rows)
    src, dst, a, r, mask, linked = jax.tree.map(np.asarray, rows)
    b = (1 - p) * linked.astype(float)
    low = min(0.0, min(r / (1 - b)))

    def values(x, y):
        if kernel == "gaussian":
            w = np.exp(-np.sum((x[:, None] - src[None, :]) ** 2, axis=-1))
        else:
            # All non-padding source vectors here have norm one.
            w = np.exp(x @ src.T - np.linalg.norm(x, axis=1, keepdims=True))
        arms = []
        for i in range(3):
            u = w * (mask & (a == i))
            arms.append((low / 3 + u @ y) / (1 / 3 + u.sum(1)))
        return np.stack(arms, axis=1)

    y = np.zeros(len(r))
    for _ in range(10000):
        new = r + b * values(dst.astype(float), y).max(1)
        if abs(new - y).max() < 1.0e-10:
            break
        y = new
    else:
        pytest.fail("reference did not converge")
    query = jnp.array([[0.4, 0.7], [1.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    q = jax.vmap(actor.values)(query)
    np.testing.assert_allclose(
        q, values(np.asarray(query, dtype=float), y), atol=4.0e-5, rtol=3.0e-5
    )
    np.testing.assert_allclose(q[:, 2], low, rtol=1.0e-5)
    regrets = jax.vmap(actor.regrets)(query)
    assert (regrets >= 0).all() and (regrets.min(1) == 0).all()
    assert error < 1.0e-5


@pytest.mark.parametrize("kernel", ["gaussian", "spherical"])
def test_reward_reversal_reverses_the_value_ranking_with_a_frozen_encoder(kernel):
    base = policy(kernel, 0.1)
    x = jnp.array([1.0, 0.0])
    answers = []
    for sign in [1, -1]:
        actor, _, _ = base.condition(logged([0, 0, sign, -sign, 0]))
        answers.append(int(actor.regrets(x).argmin()))
    assert answers == [0, 1]


@pytest.mark.parametrize("kernel", ["gaussian", "spherical"])
def test_loo_matches_explicit_joint_counts_with_padding_and_zero_keys(kernel):
    rows = logged([-0.2, 0.1, 0.4, 0.6, 0.1])
    keys = rows.source.at[2].set(0.0)
    y = jnp.array([0.3, 0.6, 0.2, 0.9, 0.4, 0.0])

    def objective(k):
        return leave_one_out(k, rows, y, 3, kernel)

    (loss, act), grad = jax.value_and_grad(objective, has_aux=True)(keys)
    w = np.asarray(affinity(keys, keys, kernel))
    actions = np.asarray(rows.action)
    scores = []
    for i in range(5):
        counts = np.full((3, 2), 1 / 6)
        for k in range(5):
            if k != i:
                counts[actions[k]] += w[i, k] * np.array([y[k], 1 - y[k]])
        probs = counts[actions[i]] / counts.sum()
        scores.append(
            [-np.array([y[i], 1 - y[i]]) @ np.log(probs), -np.log(probs.sum())]
        )
    np.testing.assert_allclose([loss, act], np.mean(scores, axis=0), atol=1.0e-6)
    assert np.isfinite(grad).all()
    np.testing.assert_array_equal(grad[-1], 0)


@pytest.mark.parametrize("mutable", [False, True])
@pytest.mark.parametrize("span", [1, 3, 14])
def test_unique_context_covers_sparse_rotated_ring_without_repeating_edges(
    mutable, span
):
    mem = replay.flat_init(10, (1,), (), jnp.int32)
    mem = mem._replace(
        edge=jnp.array([3, 3, 0, 3, 2, 3, 0, 0, 3, 3], jnp.uint8),
        storage=mem.storage._replace(obs=jnp.arange(10, dtype=jnp.float32)[:, None]),
    )
    if mutable:
        mem = replay.as_refs(mem)
    for seed in range(4):
        _, batch = replay.sample_context(mem, jax.random.key(seed), 12, span)
        source = np.asarray(batch.obs[:, :-1, 0])[batch.valid]
        dest = np.asarray(batch.obs[:, 1:, 0])[batch.valid]
        np.testing.assert_array_equal(np.sort(source), [0, 1, 3, 4, 5, 8, 9])
        np.testing.assert_array_equal(dest, (source + 1) % 10)


def test_one_transition_never_votes_for_its_own_label():
    rows = logged([0, 0, 0, 0, 0])
    rows = rows._replace(valid=jnp.arange(6) == 0)
    loss, action = leave_one_out(rows.source, rows, jnp.zeros(6), 3, "spherical")
    np.testing.assert_allclose([loss, action], np.log([6, 3]), atol=1e-6)

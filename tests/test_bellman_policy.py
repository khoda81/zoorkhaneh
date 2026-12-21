"""C1 against a dense Bellman iteration independent of the rank-space solve."""

from dataclasses import replace

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from zoorkhaneh import actor_io
from zoorkhaneh.algorithms.bellman import BellmanPolicy, BellmanTable
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.engine import learner, replay
from zoorkhaneh.engine.replay_runtime import ReplayWriter
from zoorkhaneh.experience import (
    EMPTY,
    LINKED,
    TERMINAL,
    Message,
    TemporalBatch,
    Transition,
)
from zoorkhaneh.model import ModelSpec
from zoorkhaneh.models.layers import EmbeddingEncoder, IdentityEncoder


def softmax(x, axis):
    z = np.exp(x - x.max(axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


def dense(base, keys, queries, actions, rewards, edges, p):
    rows = np.flatnonzero(edges != EMPTY)
    taken = actions[rows]
    beta = softmax(keys[rows], 0)
    w = softmax(queries, 1) @ beta.T
    raw = base[rows, taken]
    q = base.copy()
    for _ in range(10000):
        backup = rewards + (1 - p) * (edges == LINKED) * np.roll(q.max(1), -1)
        new = base + (w @ (backup[rows] - raw))[:, None]
        new[rows, taken] = backup[rows]
        if np.max(np.abs(new - q)) < 1e-12:
            return new, beta.T @ new[rows]
        q = new
    pytest.fail("reference iteration did not converge")


@pytest.mark.parametrize("p", [0.0, 0.13, 1.0])
@pytest.mark.parametrize("actions_count", [1, 2, 5])
def test_dense_equivalence_and_free_action_gaps(p, actions_count):
    # A chain wraps from 8 to 0. Row 4 is live, 5 is unused.
    edges = np.array(
        [LINKED, TERMINAL, LINKED, LINKED, EMPTY, EMPTY, TERMINAL, LINKED, LINKED]
    )
    n, width = len(edges), 3
    rng = np.random.default_rng(42)
    base = rng.normal(size=(n, actions_count))
    keys, queries = rng.normal(size=(2, n, width))
    keys[edges == EMPTY] = 1000  # must not steal mass from recorded rows
    rewards = rng.normal(size=n)
    actions = rng.integers(actions_count, size=n)
    want, pooled = dense(base, keys, queries, actions, rewards, edges, p)
    table = BellmanTable(jnp.asarray(keys), jnp.asarray(base))
    result = jax.jit(BellmanTable.solve, static_argnames="p")(
        table, queries, actions, rewards, edges, p=p
    )
    np.testing.assert_allclose(result.values, want, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(result.pooled, pooled, atol=1e-5, rtol=1e-5)
    for i, a in enumerate(actions):
        free = (
            np.delete(np.arange(actions_count), a)
            if edges[i]
            else np.arange(actions_count)
        )
        shifts = np.asarray(result.values)[i, free] - base[i, free]
        if len(free):
            np.testing.assert_allclose(shifts, shifts[0], atol=1e-6)


def test_tiny_p_at_live_endpoint():
    # y = 1 + (1-p)y. In float32, forming 1-p directly gives one.
    table = BellmanTable(jnp.zeros((2, 2)), jnp.zeros((2, 2)))
    solution = table.solve(
        table.keys,
        jnp.zeros(2, jnp.int32),
        jnp.array([1.0, 0.0]),
        jnp.array([LINKED, EMPTY]),
        p=1e-10,
    )
    np.testing.assert_allclose(solution.values, 1e10, rtol=1e-6)


def populated():
    key = jax.random.key(42)
    policy = BellmanPolicy.create(
        EmbeddingEncoder.create(key, 8, 3),
        jax.ShapeDtypeStruct((), jnp.int32),
        3,
        capacity=5,
        p=0.25,
        latent_dim=1,
    )
    writer = ReplayWriter(policy.replay, seed=42)
    transitions = [
        None,
        Transition(1, 2.0, False),
        Transition(0, -1.0, True),
        None,
        Transition(2, 0.5, False),
    ]
    patch = writer.plan((1, Message(np.int32(i), t)) for i, t in enumerate(transitions))
    policy, _ = policy.insert(patch, key)
    return policy, writer


def test_c1_readout_and_frozen_reward_transfer():
    policy, _ = populated()
    assert isinstance(policy.replay, replay.FlatReplay)
    latent = jnp.array([0.75])
    solution = policy.solve(latent)
    values = jax.jit(jax.vmap(policy.values_at, in_axes=(0, None)))(
        jnp.arange(5), latent
    )
    # Node 2 follows a terminal, with no outgoing transition. Node 4 is live.
    rows = np.array([0, 1, 3, 4])
    np.testing.assert_allclose(values[rows], solution.values[rows], atol=1e-5)
    np.testing.assert_allclose(values[0, 1], 2 + 0.75 * max(values[1]), atol=1e-5)
    np.testing.assert_allclose(values[1, 0], -1, atol=1e-5)
    np.testing.assert_allclose(values[3, 2], 0.5 + 0.75 * max(values[4]), atol=1e-5)
    unseen = jnp.int32(6)
    query = jnp.concatenate((policy.encoder.encode(unseen), latent))
    expected = jax.nn.softmax(query) @ solution.pooled
    np.testing.assert_allclose(policy.values_at(unseen, latent), expected, atol=1e-6)
    storage = policy.replay.storage
    changed = replace(
        policy,
        replay=policy.replay._replace(
            storage=storage._replace(reward=storage.reward.at[1].add(5))
        ),
    )
    assert not np.allclose(changed.values_at(unseen, latent), expected)


def test_gradients_and_replacement():
    key = jax.random.key(8)
    policy, writer = populated()
    batch = TemporalBatch(
        jnp.array([[6, 7]]), jnp.array([[0]]), jnp.array([[1.0]]), jnp.array([[LINKED]])
    )
    weights, bind = policy.partition()

    def loss(w):
        return bind(w).loss(batch, key)

    gradient = jax.jit(jax.grad(loss))(weights)
    for leaf in jax.tree.leaves(gradient):
        assert np.isfinite(leaf).all() and 0 < np.linalg.norm(leaf)
    for leaf in [gradient[1].keys, gradient[1].base]:
        np.testing.assert_array_equal(leaf[2], 0)
    direction = jax.tree.map(lambda x: jax.random.normal(key, x.shape), weights)
    plus = jax.tree.map(lambda x, d: x + 0.001 * d, weights, direction)
    minus = jax.tree.map(lambda x, d: x - 0.001 * d, weights, direction)
    tangent = sum(
        jnp.vdot(a, b)
        for a, b in zip(
            jax.tree.leaves(gradient), jax.tree.leaves(direction), strict=True
        )
    )
    np.testing.assert_allclose(
        tangent, (loss(plus) - loss(minus)) / 0.002, atol=0.002, rtol=0.003
    )

    optimizer = optax.adam(0.01)
    _, state = optimizer.update(
        gradient, learner.init_optimizer(optimizer, policy), weights
    )
    patch = writer.plan([(1, Message(np.int32(5), Transition(0, 2.0, False)))])
    nxt, reset = policy.insert(patch, key, state)
    assert nxt.replay.storage.obs[0] == 5
    assert policy.replay.storage.obs[0] == 0
    assert nxt.replay.edge[0] == EMPTY and nxt.replay.edge[4] == LINKED
    for old, new in zip(policy.decoder, nxt.decoder, strict=True):
        assert not np.array_equal(old[0], new[0])
        np.testing.assert_array_equal(old[1:], new[1:])
    for old, new in zip(jax.tree.leaves(state), jax.tree.leaves(reset), strict=True):
        if old.ndim and len(old) == 5:
            np.testing.assert_array_equal(new[0], 0)
            np.testing.assert_array_equal(old[1:], new[1:])
        else:
            np.testing.assert_array_equal(old, new)


def test_snapshot_contains_replay_and_weights(monkeypatch):
    monkeypatch.syspath_prepend(".")
    spec = ModelSpec.from_space(
        "experiments.bellman.c1", gym.spaces.Box(-1, 1, (2,)), 3
    )
    policy = spec.build(jax.random.key(3), p=0.05)
    assert isinstance(policy, BellmanPolicy)
    z = jnp.empty((0,))
    np.testing.assert_array_equal(policy.values_at(jnp.ones(2), z), jnp.zeros(3))
    writer = ReplayWriter(policy.replay, seed=42)
    patch = writer.plan(
        [(1, Message(np.ones(2))), (1, Message(np.zeros(2), Transition(1, -3.0, True)))]
    )
    policy, _ = policy.insert(patch, jax.random.key(5))
    data = actor_io.dumps("example", spec, ActorSnapshot(2, policy))
    restored = actor_io.loads(data, jax.devices("cpu")[0]).snapshot.actor
    assert isinstance(restored, BellmanPolicy)
    np.testing.assert_array_equal(restored.values_at(jnp.ones(2), z)[1], -3.0)
    for x, y in zip(jax.tree.leaves(policy), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(x, y)


def test_multi_head_collision_and_close():
    policy = BellmanPolicy.create(
        IdentityEncoder(1),
        jax.ShapeDtypeStruct((1,), jnp.float32),
        2,
        capacity=8,
        p=0.2,
    )
    # The first heads land on 0 and 2. Stream 1 displaces stream 2 to 5.
    writer = ReplayWriter(policy.replay, seed=1212)

    def message(i, reward=None):
        edge = None if reward is None else Transition(0, reward, False)
        return Message(np.array([i], np.float32), edge)

    first = writer.plan([(1, message(10)), (2, message(20)), (1, message(11, 2))])
    policy, _ = policy.insert(first, jax.random.key(42))
    # Three writes, padded to four. The extra write must be dropped.
    second = writer.plan([(1, message(12, 3)), (2, message(21, 7))])
    updated, _ = policy.insert(second, jax.random.key(43))
    memory = updated.replay
    np.testing.assert_array_equal(np.flatnonzero(memory.edge), [0, 1, 5])
    np.testing.assert_array_equal(
        memory.storage.obs[[0, 1, 2, 5, 6], 0], [10, 11, 12, 20, 21]
    )
    np.testing.assert_array_equal(
        memory.storage.reward[jnp.array([0, 1, 5])], [2, 3, 7]
    )
    for old, new in zip(policy.decoder, updated.decoder, strict=True):
        np.testing.assert_array_equal(
            np.flatnonzero(np.any(old != new, axis=1)), [2, 5, 6]
        )
    values = updated.solve(jnp.empty(0)).values
    for i in [0, 1, 5]:
        np.testing.assert_allclose(
            values[i, 0],
            memory.storage.reward[i] + 0.8 * values[i + 1].max(),
            atol=1e-5,
        )
    closed = writer.plan([(1, None), (2, None)])
    assert closed is None
    unchanged, _ = updated.insert(closed, jax.random.key(44))
    for x, y in zip(jax.tree.leaves(updated), jax.tree.leaves(unchanged), strict=True):
        np.testing.assert_array_equal(x, y)


def test_near_ties_do_not_cycle():
    # The two actions on the terminal row differ by a few float32 ulps.
    base = jnp.array([[-1.3226997, -0.9972468], [0.39977422, -0.95646274]])
    table = BellmanTable(jnp.zeros((2, 1)), base)
    result = table.solve(
        table.keys,
        jnp.zeros(2, jnp.int32),
        jnp.ones(2),
        jnp.array([LINKED, TERMINAL]),
        p=0.01,
    )
    np.testing.assert_allclose(result.values[:, 0], [1.99, 1.0], atol=1e-6)


@pytest.mark.parametrize("p", [0.0, 1e-20, 1e-12, 0.2, 1.0])
def test_unit_reward_returns_at_discount_boundaries(p):
    keep = 1 - p
    expected = jnp.array([1 + keep + keep**2, 1 + keep, 1.0])
    table = BellmanTable(jnp.zeros((3, 1)), jnp.stack([expected, jnp.zeros(3)], axis=1))
    result = table.solve(
        table.keys,
        jnp.zeros(3, jnp.int32),
        jnp.ones(3),
        jnp.array([LINKED, LINKED, TERMINAL]),
        p=p,
    )
    np.testing.assert_allclose(result.values[:, 0], expected, atol=1e-6)

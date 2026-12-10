import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from zoorkhaneh.engine import learner, replay
from zoorkhaneh.model import ModelSpec
from zoorkhaneh.engine.replay_runtime import ReplayRuntime
from zoorkhaneh.engine.trainer import Policy, Trainer


def assert_tree_equal(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            x, y = jax.random.key_data(x), jax.random.key_data(y)
        np.testing.assert_array_equal(x, y)


def experience(valid):
    valid = np.asarray(valid, bool).reshape(-1, 2)
    n = len(valid)
    return replay.Step(
        np.zeros((n, 2), np.int32), valid.astype(np.float32),
        np.arange(n * 8, dtype=np.float32).reshape(n, 2, 4) / 10,
        np.zeros_like(valid), np.zeros_like(valid), valid,
    )


def make_engine(mutable=False):
    # No gym.make, collector, background thread or experiment configuration.
    spec = ModelSpec.from_space(
        "zoorkhaneh.models.mlp", gym.spaces.Box(-np.inf, np.inf, (4,)), 2
    )
    definition = spec.build()
    optimizer = optax.adam(.003)
    state = learner.init(definition, optimizer, jax.random.key(42))
    memory = ReplayRuntime(
        replay.init(jnp.zeros((2, 4)), 5, (), jnp.int32), mutable=mutable
    )
    return Trainer(Policy(spec, definition, state.params), optimizer, state.optimizer,
                   memory, state.key, gamma=.99, batch_size=8, temporal_size=3)


@pytest.mark.parametrize("mutable", [False, True])
def test_engine_matches_functional_update_and_restarts(mutable):
    engine = make_engine(mutable)
    with pytest.raises(ValueError, match="empty replay"):
        engine.update(1)
    engine.replay.append(experience([[True, True], [True, False]]))
    initial = engine.policy_snapshot(include_optimizer=True)
    storage = engine.replay.snapshot()
    state = engine.state
    reference = learner.compile_updates(
        engine.policy.definition, engine.optimizer, .99, 8, 2, 3,
    )
    want_state, want_metrics = reference(state, storage)
    actual_state, actual_metrics = engine.update(2)
    assert_tree_equal(actual_state, want_state)
    assert_tree_equal(actual_metrics, want_metrics)
    assert_tree_equal(engine.policy.params, want_state.params)
    # Restore a consistent policy/optimizer/key without altering replay.
    engine.restore_policy(initial)
    assert_tree_equal(engine.state, state)
    assert engine.replay.size == 3
    again, metrics = engine.update(2)
    assert_tree_equal(again, actual_state)
    assert_tree_equal(metrics, actual_metrics)
    # Policy-only restoration resets optimizer moments, not the PRNG.
    key = engine.state.key
    inference = engine.policy_snapshot()
    assert inference.optimization is None
    engine.restore_policy(inference)
    assert_tree_equal(engine.optimizer_state, engine.optimizer.init(inference.params))
    assert_tree_equal(engine.state.key, key)
    with pytest.raises(ValueError, match="positive"):
        engine.update(0)


@pytest.mark.parametrize("mutable", [False, True])
@pytest.mark.parametrize("spacing", [2, 5])
def test_runtime_tracks_exact_size_and_owns_snapshots(mutable, spacing):
    runtime = ReplayRuntime(replay.init(jnp.zeros((2, 4)), spacing, (), jnp.int32),
                            mutable=mutable)
    runtime.append(experience([[True, True]]))
    snapshot = runtime.snapshot()
    expected = jax.tree.map(lambda x: np.array(x, copy=True), snapshot)
    rng = np.random.default_rng(42)
    for n in [1, 3, 10, 2, 7]:
        runtime.append(experience(rng.random((n, 2)) > .5))
        assert runtime.size == int(runtime.snapshot().index.size)
    runtime.append(experience(np.zeros((spacing + 1, 2), bool)))
    assert runtime.size == 0
    assert_tree_equal(snapshot, expected)
    runtime.restore(snapshot)
    assert runtime.size == 2
    assert_tree_equal(runtime.snapshot(), snapshot)
    runtime.append(experience([[True, False]]))
    assert_tree_equal(snapshot, expected)
    with pytest.raises(ValueError, match="layout mismatch"):
        runtime.restore(replay.init(jnp.zeros((2, 4)), spacing + 1, (), jnp.int32))


@pytest.mark.parametrize("mutable", [False, True])
def test_runtime_initializes_readiness_from_existing_wrapped_storage(mutable):
    storage = replay.init(jnp.zeros((2, 4)), 5, (), jnp.int32)
    storage = replay.append_many(storage, jax.device_put(
        experience([[True, True], [False, True], [True, True],
                    [False, False], [True, False], [True, True]])
    ))
    runtime = ReplayRuntime(storage, mutable=mutable)
    assert runtime.size == 5
    runtime.append(experience([[False, False], [False, False]]))
    assert runtime.size == 3
    assert int(runtime.snapshot().index.size) == 3

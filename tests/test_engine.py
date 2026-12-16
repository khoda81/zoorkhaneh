import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from zoorkhaneh.engine import learner, replay
from zoorkhaneh.engine.replay_runtime import HeadReplay
from zoorkhaneh.engine.trainer import Policy, Trainer
from zoorkhaneh.experience import Message, Transition
from zoorkhaneh.model import ModelSpec


def assert_tree_equal(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            x, y = jax.random.key_data(x), jax.random.key_data(y)
        np.testing.assert_array_equal(x, y)


def experience():
    observations = np.arange(16, dtype=np.float32).reshape(4, 4) / 10
    return [(1, Message(observations[0]))] + [
        (1, Message(obs, Transition(np.int32(0), 1.0, False)))
        for obs in observations[1:]
    ]


def make_engine(mutable=False):
    # No gym.make, collector, background thread or experiment configuration.
    spec = ModelSpec.from_space(
        "zoorkhaneh.models.mlp", gym.spaces.Box(-np.inf, np.inf, (4,)), 2
    )
    definition = spec.build()
    optimizer = optax.adam(.003)
    state = learner.init(definition, optimizer, jax.random.key(42))
    memory = HeadReplay.empty(10, spec.storage_spec(), (), jnp.int32,
                              seed=42, device=state.key.device, mutable=mutable)
    return Trainer(Policy(spec, definition, state.params), optimizer, state.optimizer,
                   memory, state.key, gamma=.99, batch_size=8, temporal_size=3)


@pytest.mark.parametrize("mutable", [False, True])
def test_engine_matches_functional_update_and_restarts(mutable):
    engine = make_engine(mutable)
    with pytest.raises(ValueError, match="empty replay"):
        engine.update(1)
    engine.replay.append(experience())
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
def test_empty_sample_preserves_model_and_optimizer_but_advances_counter(mutable):
    engine = make_engine(mutable)
    engine.replay.append(experience())
    engine.update(1)
    before = engine.state
    count = engine.updates

    def empty_sample(memory, key, batch_size, temporal_size):
        key, _ = jax.random.split(key)
        shape = (batch_size, temporal_size)
        # NaN observations ensure this test also catches evaluating the
        # model before checking whether the sample contains valid edges.
        batch = replay.TemporalBatch(
            jnp.full((batch_size, temporal_size + 1, 4), jnp.nan, jnp.float32),
            jnp.zeros(shape, jnp.int32),
            jnp.zeros(shape, jnp.float32),
            jnp.zeros(shape, jnp.uint8),
        )
        return key, batch

    engine.replay.sample_from = empty_sample
    after, metrics = jax.block_until_ready(engine.update(3))
    assert_tree_equal(before.params, after.params)
    assert_tree_equal(before.optimizer, after.optimizer)
    assert engine.updates == count + 3
    expected_key = before.key
    for _ in range(3):
        expected_key, _ = jax.random.split(expected_key)
        expected_key, _ = jax.random.split(expected_key)
    assert_tree_equal(after.key, expected_key)
    assert all(float(value) == 0. for value in metrics.values())

    # A subsequent nonempty sample can still update the optimizer.
    engine.replay.sample_from = replay.sample
    trained, _ = jax.block_until_ready(engine.update(1))
    assert engine.updates == count + 4
    assert any(not np.array_equal(a, b) for a, b in
               zip(jax.tree.leaves(after.optimizer), jax.tree.leaves(trained.optimizer)))

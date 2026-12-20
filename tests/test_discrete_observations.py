"""Categorical Gym observations use the existing scalar integer replay path."""
import json
from dataclasses import asdict

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from zoorkhaneh import actor_io
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.engine import replay
from zoorkhaneh.engine.replay_runtime import HeadReplay
from zoorkhaneh.engine.scheduler import stage_experience
from zoorkhaneh.model import ModelSpec
from zoorkhaneh.models.layers import EmbeddingEncoder
from zoorkhaneh.observation import ObservationCodec


@pytest.mark.parametrize('nested', [False, True])
def test_discrete_metadata_replay_and_loss(nested):
    categorical = gym.spaces.Discrete(4, start=7)
    space = (gym.spaces.Dict({'direction': categorical,
                             'image': gym.spaces.Box(0, 255, (2, 2), np.uint8)})
             if nested else categorical)
    spec = ModelSpec.from_space('zoorkhaneh.models.mlp', space, 2)
    restored = ModelSpec.from_dict(json.loads(json.dumps(asdict(spec))))
    assert spec == restored and spec.observation_space() == space
    assert spec != ModelSpec.from_space(spec.module,
        gym.spaces.Dict({'direction': gym.spaces.Discrete(5, start=7),
                         'image': space['image']}) if nested else gym.spaces.Discrete(5, start=7), 2)
    codec = ObservationCodec(spec.storage_spec())

    def obs(category):
        value = np.int64(category)
        return spec.prepare_observation({'direction': value, 'image': np.zeros((2, 2), np.uint8)}
                                        if nested else value)

    x, y = obs(7), obs(8)
    decoded = codec.decode(codec.encode(x))
    scalar = decoded['direction'] if nested else decoded
    assert scalar.dtype == np.int32 and scalar.shape == () and scalar.item() == 7
    assert codec.nbytes == (8 if nested else 4)
    with pytest.raises(ValueError, match='invalid Discrete observation'):
        obs(11)
    memory = HeadReplay(replay.flat_init(8, spec.storage_spec(), (), np.int32), seed=0)
    stage_experience(memory, [(1, codec.encode(x), 0, 0, 0.),
                              (1, codec.encode(y), 2, 1, 1.)])
    memory.commit_staged()
    assert memory.size == 1
    _, batch = memory.sample(jax.random.key(1), 32, 2)
    policy = spec.build(gamma=1.)
    params = policy.init(jax.random.key(2))
    loss, grads = jax.jit(jax.value_and_grad(policy.loss))(params, batch, jax.random.key(3))
    assert np.isfinite(loss) and all(np.isfinite(g).all() for g in jax.tree.leaves(grads))
    assert int(jax.jit(policy.sample)(params, x, jax.random.key(4))) in (0, 1)
    cpu = jax.devices('cpu')[0]
    snapshot = actor_io.loads(actor_io.dumps('example-v0', spec, ActorSnapshot(1, params, policy.gamma)), cpu)
    assert snapshot.model == spec
    z = np.array([0.75], np.float32)
    np.testing.assert_array_equal(
        snapshot.build().action_values(snapshot.snapshot.actor, x, z),
        policy.action_values(jax.device_put(params, cpu), x, z),
    )


def test_embedding_indexes_nonzero_start_and_safe_invalid_slots():
    encoder = EmbeddingEncoder(4, 3, start=-5)
    params = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)
    np.testing.assert_array_equal(jax.jit(encoder.apply)(params, jnp.int32(-3)), params[2])
    assert np.isfinite(encoder.apply(params, jnp.int32(0))).all()


def test_tuple_category_and_box_order():
    space = gym.spaces.Tuple((gym.spaces.Discrete(3), gym.spaces.Box(-1, 1, (2,), np.float32)))
    spec = ModelSpec.from_space('zoorkhaneh.models.mlp', space, 2)
    obs = spec.prepare_observation((2, np.array([1, 0], np.float32)))
    policy = spec.build(gamma=.99)
    params = policy.init(jax.random.key(0))
    assert params.encoder[0].shape == (3, 64)
    assert params.encoder[1][0].shape == (2, 64)
    assert jax.jit(policy.encoder.apply)(params.encoder, obs).shape == (64,)


def test_collect_converts_discrete_reset_and_step():
    from scripts.collect import collect

    spec = ModelSpec.from_space('zoorkhaneh.models.mlp', gym.spaces.Discrete(3), 2)
    codec = ObservationCodec(spec.storage_spec())
    policy = spec.build(gamma=.99)
    snapshot = ActorSnapshot(0, policy.init(jax.random.key(0)), 0.99)

    class Env:
        def reset(self, *, seed=None):
            return np.int64(1), {}

        def step(self, action):
            return np.int64(2), 1., False, True, {}

    messages = []

    class Stream:
        def send(self, message):
            messages.append(codec.decode(codec.encode(message.observation)))

    assert collect([Env()], [Stream()], policy, lambda: snapshot, steps=1, seeds=[0],
                   key=jax.random.key(1), codec=codec, prepare=spec.prepare_observation) == (1, 1)
    assert [int(x) for x in messages] == [1, 2, 1]
    assert all(x.dtype == np.int32 for x in messages)

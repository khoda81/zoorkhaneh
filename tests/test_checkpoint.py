from dataclasses import replace

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from scripts.train import parse_train_config
from zoorkhaneh import actor_io, checkpoint, replay_io
from zoorkhaneh.engine import learner, replay
from zoorkhaneh.runtime import train

from tests.settings import make_config


def assert_tree_equal(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("mutable", [False, True])
def test_checkpoint_roundtrip_and_next_update(tmp_path, mutable):
    args = make_config(
        gamma=0.99, device="cpu", envs=2, lane_capacity=8,
        mutable_replay=mutable, batch_size=4, update_chunk=2,
    )
    from zoorkhaneh.models.mlp import make_policy
    model = make_policy(gym.spaces.Box(-np.inf, np.inf, (4,)), 2)
    opt = optax.adam(args.lr)
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        state = learner.init(model, opt, jax.random.key(42))
        obs = jnp.zeros((2, 4))
        memory = replay.append(replay.init(obs, 8, (), np.int32), replay.Step(
            jnp.zeros(2, jnp.int32), jnp.ones(2), obs + 1,
            jnp.zeros(2, bool), jnp.zeros(2, bool), jnp.ones(2, bool),
        ))
        active = replay.as_refs(memory) if mutable else memory
        update = learner.compile_updates(model, opt, args.gamma, 4, 2)
        state, _ = update(state, active)
        path = tmp_path / "run.ckpt"
        counters = checkpoint.Counters(env_steps=2, updates=2, wall_time_s=3.0)
        checkpoint.save(path, args, state, active, counters)
        loaded, ring, actual = checkpoint.restore(
            path, args, learner.init(model, opt, jax.random.key(0)), 4, (), np.int32, cpu
        )
        assert actual == counters
        assert_tree_equal((loaded.params, loaded.optimizer), (state.params, state.optimizer))
        np.testing.assert_array_equal(jax.random.key_data(loaded.key), jax.random.key_data(state.key))
        assert_tree_equal(ring, memory)
        resumed = replay.as_refs(ring) if mutable else ring
        expected, _ = update(state, active)
        actual, _ = update(loaded, resumed)
        assert_tree_equal((actual.params, actual.optimizer), (expected.params, expected.optimizer))
        np.testing.assert_array_equal(jax.random.key_data(actual.key), jax.random.key_data(expected.key))


def test_restart_lanes_preserves_old_successor_and_no_fake_transition():
    memory = replay.init(jnp.zeros((2, 1)), 4, (), np.int32)
    for n in range(7):
        obs = jnp.full((2, 1), n + 1, dtype=jnp.float32)
        memory = replay.append(memory, replay.Step(
            jnp.zeros(2, jnp.int32), jnp.ones(2), obs,
            jnp.zeros(2, bool), jnp.zeros(2, bool), jnp.ones(2, bool),
        ))
    old = replay_io.export(memory)
    fresh = jnp.full((2, 1), 100.0)
    restarted = replay.restart_lanes(memory, fresh)
    after = replay_io.export(restarted)
    assert len(after.reward) == len(old.reward) - 2
    assert np.all(after.next_obs < 100)
    assert np.all(after.next_obs - after.obs == 1)
    assert np.all(after.reward == 1)
    restarted = replay.append(restarted, replay.Step(
        jnp.zeros(2, jnp.int32), jnp.full(2, 3.0), fresh + 1,
        jnp.zeros(2, bool), jnp.zeros(2, bool), jnp.ones(2, bool),
    ))
    after = replay_io.export(restarted)
    mask = after.obs[:, 0] == 100
    assert mask.sum() == 2
    assert np.all(after.next_obs[mask] == 101)
    assert np.all(after.reward[mask] == 3)


@pytest.mark.parametrize("mutable", [False, True])
def test_online_resume_and_actor_warm_start(tmp_path, mutable, monkeypatch):
    path = str(tmp_path / "run.ckpt")
    actor = str(tmp_path / "actor.npz")
    args = make_config(
        gamma=0.99, device="cpu", envs=2, lane_capacity=64, steps=64,
        batch_size=4, collect_chunk=4, update_chunk=2,
        eval_episodes=0, mutable_replay=mutable, checkpoint_path=path,
        checkpoint_every=16, actor_path=actor,
    )
    first = train(args, lambda _: None)
    saved = checkpoint.metadata(path)["counters"]
    assert saved["env_steps"] == first["env_steps"] == 64
    assert saved["updates"] == first["updates"]
    assert checkpoint.metadata(path)["config"]["seed"] == first["seed"]
    resumed = parse_train_config(["--resume", path, "--steps", "128"])
    assert resumed.model == args.model
    assert resumed.lane_capacity == 64 and resumed.mutable_replay == mutable
    result = train(resumed, lambda _: None)
    assert result["env_steps"] == 128
    assert result["updates"] > first["updates"]
    assert result["replay_size"] > first["replay_size"]
    assert checkpoint.metadata(path)["counters"]["updates"] == result["updates"]
    loaded = actor_io.load(actor, jax.devices("cpu")[0])
    assert loaded.snapshot.version == result["updates"]

    # With no collected transitions the learner cannot update. This isolates
    # actor warm-start from any learning or arbitrary warmup thresholds.
    from zoorkhaneh.collectors import gymnasium as collector

    monkeypatch.setattr(collector, "collect", lambda *a, **kw: 0)
    new_actor = str(tmp_path / "warm.npz")
    warm = replace(
        args, steps=2, checkpoint_path=None,
        init_actor=actor, actor_path=new_actor,
    )
    assert train(warm, lambda _: None)["updates"] == 0
    warmed = actor_io.load(new_actor, jax.devices("cpu")[0])
    assert_tree_equal(warmed.snapshot.actor, loaded.snapshot.actor)


def test_offline_resume_exact_budget(tmp_path):
    demo, path = str(tmp_path / "demo.npz"), str(tmp_path / "run.ckpt")
    batch = replay.Batch(
        np.zeros((4, 4), np.float32), np.zeros(4, np.int32),
        np.ones(4, np.float32), np.ones(4, bool), np.ones((4, 4), np.float32),
    )
    replay_io.save(demo, batch, "CartPole-v1")
    args = make_config(
        gamma=0.99, device="cpu", envs=2, lane_capacity=16, batch_size=4,
        update_chunk=2, offline_updates=5, load_replay=(demo,),
        eval_episodes=0, checkpoint_path=path, checkpoint_every=2,
    )
    first = train(args, lambda _: None)
    assert first["updates"] == 5
    resumed = parse_train_config(["--resume", path, "--offline-updates", "8"])
    assert not resumed.load_replay
    second = train(resumed, lambda _: None)
    assert second["updates"] == 8
    assert second["replay_size"] == first["replay_size"]
    assert second["env_steps"] == 0


def test_legacy_checkpoint_leaf_layout(tmp_path):
    import json
    from dataclasses import asdict
    from typing import NamedTuple

    from zoorkhaneh.models.mlp import make_policy

    class LegacyWeights(NamedTuple):
        affine: tuple
        norm: tuple

    class LegacyParams(NamedTuple):
        actor: tuple
        value: tuple
        feature: LegacyWeights
        anchor: tuple

    cpu = jax.devices("cpu")[0]
    args = make_config(gamma=0.99, device="cpu", envs=2, lane_capacity=8)
    policy = make_policy(gym.spaces.Box(-np.inf, np.inf, (4,)), 2)
    optimizer = optax.adam(args.lr)
    with jax.default_device(cpu):
        template = learner.init(policy, optimizer, jax.random.key(42))
        legacy = LegacyParams(
            (LegacyWeights(template.params.decoder, ()),), (),
            LegacyWeights((), ()), (),
        )
        # Populate moments using the actual legacy pytree structure.
        grads = jax.tree.map(jnp.ones_like, legacy)
        _, moments = optimizer.update(grads, optimizer.init(legacy), legacy)
        old_state = learner.State(legacy, moments, template.key)
        memory = replay.init(jnp.zeros((2, 4)), 8, (), np.int32)
        path = tmp_path / "old.ckpt"
        checkpoint.save(path, args, old_state, memory, checkpoint.Counters())
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        meta = json.loads(arrays["metadata"].item())
        meta["format"] = 1
        # Construct the old independent time-major layout, with different heads.
        edge = np.zeros((8, 2), np.uint8)
        edge[0, 0] = edge[2, 1] = replay.LINKED
        old_obs = np.zeros((8, 2, 4), np.float32)
        old_obs[1, 0] = old_obs[3, 1] = 1
        old_reward = np.zeros((8, 2), np.float32)
        old_reward[1, 0] = 2
        old_reward[3, 1] = 3
        old_values = (edge, np.array([2, 4], np.int32), np.int32(4), np.int32(2),
                      old_obs, np.zeros((8, 2), np.int32), old_reward)
        arrays.pop("replay_7")
        arrays.update({f"replay_{i}": value for i, value in enumerate(old_values)})
        config = asdict(args)
        config["capacity"] = config.pop("lane_capacity") * args.envs
        config.pop("model")
        config.update(critic="latent", architecture="silu", hidden=[64, 64],
                      latent_dim=1, initializer="native", detach_value=False,
                      warmup=1024, epsilon=0.1)
        meta["config"] = config
        arrays["metadata"] = np.asarray(json.dumps(meta))
        with path.open("wb") as file:
            np.savez(file, **arrays)
        migrated = checkpoint.saved_config(checkpoint.metadata(path))
        assert "warmup" not in migrated and "epsilon" not in migrated
        restored, ring, _ = checkpoint.restore(path, args, template, 4, (), np.int32, cpu)
        assert_tree_equal(restored.params, template.params)
        exported = replay_io.export(ring)
        np.testing.assert_array_equal(exported.reward, [2, 3])
        np.testing.assert_array_equal(exported.obs, np.zeros((2, 4)))
        np.testing.assert_array_equal(exported.next_obs, np.ones((2, 4)))
        assert int(ring.index.cursor) == 7
        for a, b in zip(jax.tree.leaves(restored.optimizer), jax.tree.leaves(moments)):
            np.testing.assert_array_equal(a, b)


def test_flat_checkpoint_legacy_capacity_config():
    from dataclasses import asdict

    args = make_config(envs=8, lane_capacity=8192)
    config = asdict(args)
    config["capacity"] = config.pop("lane_capacity") * args.envs
    migrated = checkpoint.saved_config({"format": 3, "config": config})
    assert migrated["lane_capacity"] == 8192
    assert "capacity" not in migrated

import json
from dataclasses import replace

import jax
import numpy as np
import pytest
from scripts.train import (
    CreateActor,
    DaemonConfig,
    Resume,
    TrainerConfig,
    create_trainer,
)
from zoorkhaneh import actor_io, checkpoint
from zoorkhaneh.engine import learner

from tests.test_engine import assert_tree_equal, experience


def settings(**overrides):
    args = TrainerConfig(
        initialization=CreateActor(env="CartPole-v1", model="zoorkhaneh.models.mlp"),
        optimizer="adam",
        lr=0.001,
        batch_size=4,
        temporal_size=2,
        seed=7,
        p=0.01,
        capacity=16,
        device="cpu",
    )
    return replace(args, **overrides)


@pytest.mark.parametrize("mutable", [True, False])
@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_resume_matches_next_update_and_replay_write(tmp_path, mutable, optimizer):
    trainer, env, config = create_trainer(
        settings(mutable_replay=mutable, optimizer=optimizer)
    )
    trainer.replay.append(experience())
    trainer.update(3)
    trainer.replay.stage([(1, None)] + experience() + [(1, None)])
    path = tmp_path / "checkpoint.npz"
    checkpoint.save(path, trainer, env, config)
    resumed, env2, _ = create_trainer(
        replace(
            config,
            initialization=Resume(path=path),
            mutable_replay=not mutable,
            seed=123,
        )
    )
    assert env == env2 and resumed.updates == 3
    assert_tree_equal(trainer.state, resumed.state)
    assert_tree_equal(trainer.replay.snapshot(), resumed.replay.snapshot())
    for engine in [trainer, resumed]:
        engine.replay.append(experience())
    assert_tree_equal(trainer.replay.snapshot(), resumed.replay.snapshot())
    assert_tree_equal(trainer.update(2), resumed.update(2))
    assert resumed.updates == 5


def test_artifact_kinds_and_settings_are_not_interchangeable(tmp_path):
    trainer, env, config = create_trainer(settings())
    trainer.replay.append(experience())
    trainer.update(2)
    full = tmp_path / "full.npz"
    memory = tmp_path / "replay.npz"
    checkpoint.save(full, trainer, env, config)
    checkpoint.save_replay(memory, trainer, env)
    with np.load(memory, allow_pickle=False) as data:
        assert json.loads(data["metadata"].item())["format"] == "zoorkhaneh/1"
    replayed, _, _ = create_trainer(settings(load_replay=memory))
    assert replayed.updates == 0
    assert_tree_equal(trainer.replay.snapshot(), replayed.replay.snapshot())
    with pytest.raises(ValueError, match="first message"):
        replayed.replay.append([experience()[1]])
    for wrong in [
        {"lr": 0.1},
        {"optimizer": "sgd"},
        {"capacity": 17},
        {"p": 0.5},
    ]:
        with pytest.raises(ValueError, match="mismatch"):
            create_trainer(settings(initialization=Resume(path=full), **wrong))
    for path in (memory, full):
        with pytest.raises(ValueError):
            actor_io.load(path, jax.devices("cpu")[0])
    with pytest.raises(ValueError):
        create_trainer(settings(initialization=Resume(path=memory)))
    with pytest.raises(ValueError):
        create_trainer(settings(initialization=Resume(path=full), load_replay=memory))
    with pytest.raises(ValueError):
        create_trainer(settings(load_replay=full))
    with np.load(memory, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["replay.0"][0] = 1
    np.savez(memory, **arrays)
    with pytest.raises(ValueError, match="topology"):
        create_trainer(settings(load_replay=memory))


@pytest.mark.parametrize("destination", ["checkpoint", "save_replay"])
def test_daemon_cannot_overwrite_model_source(tmp_path, destination):
    source = tmp_path / "model.py"
    original = "from zoorkhaneh.models.mlp import make_policy\n"
    source.write_text(original)
    config = DaemonConfig(
        **vars(settings(initialization=CreateActor(env="CartPole-v1", model=str(source)))),
        **{destination: source},
    )
    with pytest.raises(ValueError, match="overwrite model source"):
        create_trainer(config)
    assert source.read_text() == original


def test_fresh_trainer_uses_learner_initialization():
    import optax

    trainer, _, config = create_trainer(settings())
    init_key, key = jax.random.split(jax.random.key(config.seed))
    policy = trainer.spec.build(init_key, p=config.p)
    expected = learner.State(policy, optax.adam(config.lr).init(policy), key)
    assert_tree_equal(trainer.state, expected)


@pytest.mark.parametrize("full", [False, True])
def test_restore_preserves_nonfinite_observations(tmp_path, full):
    trainer, env, config = create_trainer(settings())
    trainer.replay.append(experience())
    path = tmp_path / "archive.npz"
    if full:
        checkpoint.save(path, trainer, env, config)
    else:
        checkpoint.save_replay(path, trainer, env)
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    # FlatReplay leaves are edge, observation, action and reward.
    arrays["replay.1"][0, :2] = [np.nan, np.inf]
    np.savez(path, **arrays)
    restore = (settings(initialization=Resume(path=path)) if full
               else settings(load_replay=path))
    restored, _, _ = create_trainer(restore)
    memory = restored.replay.snapshot()
    assert memory is not None
    obs = np.asarray(memory.storage.obs)
    assert np.isnan(obs[0, 0])
    assert np.isposinf(obs[0, 1])


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("mutable", [False, True])
@pytest.mark.parametrize("has_head", [False, True])
def test_empty_replay_round_trip(tmp_path, full, mutable, has_head):
    trainer, env, config = create_trainer(settings(mutable_replay=mutable))
    assert trainer.replay.snapshot() is None
    if has_head:
        trainer.replay.stage(experience()[:1])
    path = tmp_path / "empty.npz"
    if full:
        checkpoint.save(path, trainer, env, config)
        restored, _, _ = create_trainer(settings(
            initialization=Resume(path=path), mutable_replay=not mutable))
    else:
        checkpoint.save_replay(path, trainer, env)
        restored, _, _ = create_trainer(settings(load_replay=path, mutable_replay=not mutable))
    assert trainer.replay.size == restored.replay.size == 0
    assert (restored.replay.snapshot() is not None) == has_head
    assert_tree_equal(trainer.replay.snapshot(), restored.replay.snapshot())
    with np.load(path, allow_pickle=False) as arrays:
        assert any(name.startswith("replay.") for name in arrays.files) == has_head
    restored.replay.append(experience())
    assert restored.replay.size == 3


def test_bellman_checkpoint_separates_policy_and_training_replay(tmp_path, monkeypatch):
    from zoorkhaneh.engine.replay_runtime import ReplayWriter

    monkeypatch.syspath_prepend(".")
    trainer, env, config = create_trainer(
        settings(initialization=CreateActor(env="CartPole-v1", model="experiments.bellman.c1"))
    )
    policy, optimizer, key = trainer.state
    writer = ReplayWriter(policy.replay, seed=3)
    key, sub = jax.random.split(key)
    policy, optimizer = policy.insert(writer.plan(experience()), sub, optimizer)
    trainer.state = learner.State(policy, optimizer, key)
    assert np.count_nonzero(policy.replay.edge) == 3
    assert trainer.replay.size == 0
    trainer.replay.append(experience()[:2])
    path = tmp_path / "bellman.npz"
    checkpoint.save(path, trainer, env, config)
    restored, _, _ = create_trainer(replace(config, initialization=Resume(path=path)))
    assert_tree_equal(restored.state, trainer.state)
    assert_tree_equal(restored.replay.snapshot(), trainer.replay.snapshot())
    # Trace the learner, including the optimizer update, without running training.
    step = learner.compile_updates(restored.optimizer, 2, 1)
    result, _ = jax.eval_shape(step, restored.state, restored.replay.snapshot())
    assert jax.tree.structure(result) == jax.tree.structure(restored.state)

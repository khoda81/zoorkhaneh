from dataclasses import replace

import jax
import numpy as np
import pytest
from scripts.train import CreateActor, Resume, TrainerConfig, create_trainer
from zoorkhaneh import actor_io, checkpoint

from tests.test_engine import assert_tree_equal, experience


def settings(**overrides):
    args = TrainerConfig(
        initialization=CreateActor(env="CartPole-v1", model="zoorkhaneh.models.mlp"),
        optimizer="adam",
        lr=0.001,
        batch_size=4,
        temporal_size=2,
        seed=7,
        gamma=0.99,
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
    replayed, _, _ = create_trainer(settings(load_replay=memory))
    assert replayed.updates == 0
    assert_tree_equal(trainer.replay.snapshot(), replayed.replay.snapshot())
    with pytest.raises(ValueError, match="first message"):
        replayed.replay.append([experience()[1]])
    for wrong in [
        {"lr": 0.1},
        {"optimizer": "sgd"},
        {"capacity": 17},
        {"gamma": 0.5},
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

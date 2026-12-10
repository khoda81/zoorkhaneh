from dataclasses import asdict, replace

import pytest
from pydantic import ValidationError

from scripts.view import ViewConfig
from tests.settings import SETTINGS, make_config, parse_training, train_argv
from zoorkhaneh.config import TrainConfig, parse_config


@pytest.mark.parametrize("kwargs,fields", [
    ({"envs": 0}, {"envs"}),
    ({"gamma": 2}, {"gamma"}),
    ({"lr": -1}, {"lr"}),
    ({"lr": float("inf")}, {"lr"}),
    ({"steps": "100"}, {"steps"}),
    ({"optimizer": "invalid"}, {"optimizer"}),
    ({"seed": -1}, {"seed"}),
    ({"seed": 2**32}, {"seed"}),
    ({"envs": 0, "gamma": 2, "lr": -1}, {"envs", "gamma", "lr"}),
])
def test_invalid_config_identifies_fields(kwargs, fields):
    with pytest.raises(ValidationError) as error:
        make_config(**kwargs)
    assert {item["loc"][0] for item in error.value.errors()} == fields


def test_capacity_relationship():
    with pytest.raises(ValidationError):
        make_config(lane_capacity=1)
    assert make_config(lane_capacity=2).lane_capacity == 2
    with pytest.raises(ValidationError, match="int32 ring indices"):
        make_config(envs=8, lane_capacity=2**28)
    assert make_config(envs=8, lane_capacity=65).lane_capacity == 65


def test_dataclass_and_cli_compatibility():
    args = parse_training([
        "--envs", "2", "--lane-capacity", "64", "--gamma", "0.9",
        "--load-replay", "a.npz", "--load-replay", "b.npz",
    ])
    assert args.envs == 2 and args.lane_capacity == 64
    assert args.gamma == 0.9 and args.load_replay == ("a.npz", "b.npz")
    assert TrainConfig(**asdict(args)) == args
    with pytest.raises(ValidationError):
        replace(args, gamma=-1)


def test_view_config_seed():
    assert parse_config(ViewConfig, ["--actor-path", "actor.npz", "--seed", "0"]).seed == 0
    with pytest.raises(ValidationError):
        ViewConfig(actor_path="actor.npz", seed=-1)


@pytest.mark.parametrize("field", [
    "env", "model", "lane_capacity", "batch_size",
    "gamma", "lr", "optimizer", "collect_chunk", "update_chunk",
    "publish_seconds", "log_seconds",
])
def test_experiment_choices_are_required(field):
    with pytest.raises(ValidationError) as error:
        TrainConfig(**{k: v for k, v in SETTINGS.items() if k != field})
    assert any(item["loc"] == (field,) and item["type"] == "missing"
               for item in error.value.errors())
    with pytest.raises(SystemExit):
        parse_config(TrainConfig, train_argv([], omit=(field,)))


def test_online_requires_steps_and_offline_does_not():
    with pytest.raises(ValidationError, match="online training requires --steps"):
        make_config(steps=None)
    assert make_config(steps=None, offline_updates=5, load_replay=("demo.npz",)).steps is None


def test_optional_features_are_off():
    args = make_config()
    assert args.seed is None
    assert args.eval_every == args.eval_episodes == args.checkpoint_every == 0
    assert not args.mutable_replay and not args.wandb


def test_undiscounted_is_allowed():
    assert parse_training(["--gamma", "1"]).gamma == 1


def test_single_lane_and_automatic_device_defaults():
    config = TrainConfig(**{k: v for k, v in SETTINGS.items() if k not in ("envs", "device")})
    assert config.envs == 1
    assert config.device is None
    cli = parse_config(TrainConfig, train_argv([], omit=("envs", "device")))
    assert cli == config


def test_temporal_size_defaults_to_one():
    assert make_config().temporal_size == 1
    assert parse_training(["--temporal-size", "8"]).temporal_size == 8
    with pytest.raises(ValidationError):
        make_config(temporal_size=0)

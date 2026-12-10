from dataclasses import asdict, replace

import pytest
from pydantic import ValidationError

from scripts.view import ViewConfig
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
        TrainConfig(**({"gamma": 0.99} | kwargs))
    assert {item["loc"][0] for item in error.value.errors()} == fields


def test_capacity_relationship():
    with pytest.raises(ValidationError, match=r"capacity \(65\) must be divisible by envs \(8\)"):
        TrainConfig(gamma=0.99, capacity=65)


def test_dataclass_and_cli_compatibility():
    args = parse_config(TrainConfig, [
        "--envs", "2", "--capacity", "64", "--gamma", "0.9",
        "--load-replay", "a.npz", "--load-replay", "b.npz",
    ])
    assert args.envs == 2 and args.capacity == 64
    assert args.gamma == 0.9 and args.load_replay == ("a.npz", "b.npz")
    assert TrainConfig(**asdict(args)) == args
    with pytest.raises(ValidationError):
        replace(args, gamma=-1)


def test_view_config_seed():
    assert parse_config(ViewConfig, ["--actor-path", "actor.npz", "--seed", "0"]).seed == 0
    with pytest.raises(ValidationError):
        ViewConfig(actor_path="actor.npz", seed=-1)


def test_gamma_is_required():
    with pytest.raises(ValidationError) as error:
        TrainConfig()
    assert error.value.errors()[0]["loc"] == ("gamma",)
    with pytest.raises(SystemExit):
        parse_config(TrainConfig, [])
    assert parse_config(TrainConfig, ["--gamma", "1"]).gamma == 1

from dataclasses import replace

import pytest
from pydantic import ValidationError
from scripts.run_rust import CreateActor, OfflineConfig
from scripts.view import ViewConfig
from zoorkhaneh.config import parse_config

SETTINGS = {
    "initialization": CreateActor(env="CartPole-v1", model="zoorkhaneh.models.mlp"),
    "lane_capacity": 8, "batch_size": 4, "gamma": .99, "lr": .003, "optimizer": "adam", "seed": 0,
}


@pytest.mark.parametrize("kwargs,fields", [
    ({"lane_capacity": 1}, {"lane_capacity"}),
    ({"lane_capacity": 2**31}, {"lane_capacity"}),
    ({"batch_size": 0}, {"batch_size"}),
    ({"temporal_size": 0}, {"temporal_size"}),
    ({"gamma": 2}, {"gamma"}),
    ({"lr": -1}, {"lr"}),
    ({"lr": float("inf")}, {"lr"}),
    ({"optimizer": "invalid"}, {"optimizer"}),
    ({"seed": -1}, {"seed"}),
    ({"seed": 2**32}, {"seed"}),
    ({"batch_size": 0, "gamma": 2, "lr": -1}, {"batch_size", "gamma", "lr"}),
])
def test_invalid_native_config_identifies_fields(kwargs, fields):
    with pytest.raises(ValidationError) as error:
        OfflineConfig(**(SETTINGS | kwargs))
    assert {item["loc"][0] for item in error.value.errors()} == fields


@pytest.mark.parametrize("field", SETTINGS)
def test_native_experiment_choices_are_required(field):
    with pytest.raises(ValidationError) as error:
        OfflineConfig(**{k: v for k, v in SETTINGS.items() if k != field})
    assert any(item["loc"] == (field,) and item["type"] == "missing"
               for item in error.value.errors())


def test_native_defaults_and_undiscounted():
    args = OfflineConfig(**(SETTINGS | {"gamma": 1.0}))
    assert args.gamma == 1
    assert args.device is None and args.temporal_size == 1
    assert args.load_replay == () and not args.mutable_replay


def test_view_config_seed():
    assert parse_config(ViewConfig, []).actor_path is None
    assert parse_config(ViewConfig, ["--policy-url", "http://localhost:9000/policy"]).policy_url == "http://localhost:9000/policy"
    with pytest.raises(ValidationError, match="choose either"):
        ViewConfig(actor_path="actor.npz", policy_url="http://localhost:9000/policy")
    assert parse_config(ViewConfig, ["--actor-path", "actor.npz", "--seed", "0"]).seed == 0
    with pytest.raises(ValidationError):
        ViewConfig(actor_path="actor.npz", seed=-1)


def test_new_entrypoint_configs():
    from scripts.benchmarks.replay import ReplayBenchmarkConfig
    from scripts.benchmarks.reward_precision import RewardPrecisionConfig
    from scripts.record import RecordConfig
    from scripts.run_rust import CreateActor, LoadActor, OfflineConfig

    shared = [
        "--load-replay", "a.npz",
        "--load-replay", "b.npz", "--lane-capacity", "8",
        "--batch-size", "4", "--gamma", ".99", "--lr", ".003",
        "--optimizer", "adam", "--seed", "0", "--mutable-replay",
    ]
    args = parse_config(OfflineConfig, [
        *shared, "initialization:load-actor", "--initialization.path", "actor.npz",
    ])
    assert isinstance(args.initialization, LoadActor)
    fresh = parse_config(OfflineConfig, [
        *shared, "initialization:create-actor", "--initialization.env", "CartPole-v1",
        "--initialization.model", "zoorkhaneh.models.mlp",
    ])
    assert isinstance(fresh.initialization, CreateActor)
    with pytest.raises(SystemExit):
        parse_config(OfflineConfig, shared)
    with pytest.raises(SystemExit):
        parse_config(OfflineConfig, [*shared, "initialization:load-actor",
                                    "--initialization.path", "actor.npz",
                                    "--initialization.env", "CartPole-v1"])
    assert args.load_replay == ("a.npz", "b.npz") and args.mutable_replay
    assert args.temporal_size == 1 and args.device is None
    assert replace(args, load_replay=()).load_replay == ()
    with pytest.raises(ValidationError):
        replace(args, lr=float("inf"))
    rec = parse_config(RecordConfig, ["--env", "CartPole-v1", "--output", "demo.npz"])
    with pytest.raises(ValidationError, match="specify --output"):
        replace(rec, output=None)
    with pytest.raises(ValidationError):
        replace(rec, keys="{}")
    precision = parse_config(RewardPrecisionConfig, [
        "--steps", "4", "--seed", "1", "--env", "CartPole-v1", "--env", "Acrobot-v1",
    ])
    assert precision.env == ("CartPole-v1", "Acrobot-v1")
    bench = parse_config(ReplayBenchmarkConfig, [
        "--gamma", ".99", "--lr", ".003", "--device", "cpu", "--lane-capacity", "8",
        "--lanes", "2", "--batch-size", "4", "--chunk", "2", "--iterations", "3",
        "--update-chunk", "2",
    ])
    with pytest.raises(ValidationError):
        replace(bench, learner_updates=5)

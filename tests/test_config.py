from dataclasses import replace

import pytest
from pydantic import ValidationError
from scripts.collect import CollectConfig
from scripts.play import PlayConfig
from scripts.train import CreateActor, TrainerConfig
from zoorkhaneh.config import parse_config

SETTINGS = {
    "initialization": CreateActor(env="CartPole-v1", model="zoorkhaneh.models.mlp"),
    "capacity": 8, "batch_size": 4, "p": .01, "lr": .003, "optimizer": "adam", "seed": 0,
}


@pytest.mark.parametrize("kwargs,fields", [
    ({"capacity": 1}, {"capacity"}),
    ({"capacity": 2**31}, {"capacity"}),
    ({"batch_size": 0}, {"batch_size"}),
    ({"temporal_size": 0}, {"temporal_size"}),
    ({"p": 2}, {"p"}),
    ({"lr": -1}, {"lr"}),
    ({"lr": float("inf")}, {"lr"}),
    ({"optimizer": "invalid"}, {"optimizer"}),
    ({"seed": -1}, {"seed"}),
    ({"seed": 2**32}, {"seed"}),
    ({"batch_size": 0, "p": 2, "lr": -1}, {"batch_size", "p", "lr"}),
])
def test_invalid_native_config_identifies_fields(kwargs, fields):
    with pytest.raises(ValidationError) as error:
        TrainerConfig(**(SETTINGS | kwargs))
    assert {item["loc"][0] for item in error.value.errors()} == fields


@pytest.mark.parametrize("field", [field for field in SETTINGS if field != "seed"])
def test_native_experiment_choices_are_required(field):
    with pytest.raises(ValidationError) as error:
        TrainerConfig(**{k: v for k, v in SETTINGS.items() if k != field})
    assert any(item["loc"] == (field,) and item["type"] == "missing"
               for item in error.value.errors())


def test_native_defaults_require_discount():
    with pytest.raises(ValidationError, match="positive discount"):
        TrainerConfig(**(SETTINGS | {"p": 0.0}))
    args = TrainerConfig(**SETTINGS)
    assert args.device is None and args.temporal_size == 1
    assert not args.mutable_replay


def test_native_seed_defaults_to_none():
    assert TrainerConfig(**{k: v for k, v in SETTINGS.items() if k != "seed"}).seed is None


def test_play_config_seed():
    assert parse_config(PlayConfig, []).actor_path is None
    assert parse_config(PlayConfig, ["--policy-url", "http://localhost:9000/policy"]).policy_url == "http://localhost:9000/policy"
    with pytest.raises(ValidationError, match="choose either"):
        PlayConfig(actor_path="actor.npz", policy_url="http://localhost:9000/policy")
    assert parse_config(PlayConfig, ["--actor-path", "actor.npz", "--seed", "0"]).seed == 0
    with pytest.raises(ValidationError):
        PlayConfig(actor_path="actor.npz", seed=-1)


def test_new_entrypoint_configs():
    from scripts.train import CreateActor, LoadActor, TrainerConfig

    shared = [
        "--capacity", "8",
        "--batch-size", "4", "--p", "1e-2", "--lr", ".003",
        "--optimizer", "adam", "--seed", "0", "--mutable-replay",
    ]
    args = parse_config(TrainerConfig, [
        *shared, "initialization:load-actor", "--initialization.path", "actor.npz",
    ])
    assert isinstance(args.initialization, LoadActor)
    fresh = parse_config(TrainerConfig, [
        *shared, "initialization:create-actor", "--initialization.env", "CartPole-v1",
        "--initialization.model", "zoorkhaneh.models.mlp",
    ])
    assert isinstance(fresh.initialization, CreateActor)
    with pytest.raises(SystemExit):
        parse_config(TrainerConfig, shared)
    override = parse_config(TrainerConfig, [*shared, "initialization:load-actor",
                                           "--initialization.path", "actor.npz",
                                           "--initialization.env", "CartPole-v1"])
    assert override.initialization.env == "CartPole-v1"
    assert args.mutable_replay
    assert args.temporal_size == 1 and args.device is None
    with pytest.raises(ValidationError):
        replace(args, lr=float("inf"))
    play = parse_config(PlayConfig, ["--env", "CartPole-v1"])
    assert play.address == "127.0.0.1:64021" and play.port == 8082
    with pytest.raises(ValidationError):
        replace(play, port=0)

@pytest.mark.parametrize("value", ["1e-2", "1e-12", "1"])
def test_daemon_and_trainer_share_one_cli(monkeypatch, value):
    from scripts.train import DaemonConfig
    monkeypatch.setenv("ZOORKHANEH_DATABASE", "test-db")
    args = parse_config(DaemonConfig, [
        "--capacity", "8", "--uri", "http://localhost:3000",
        "--batch-size", "4", "--p", value, "--lr", ".003",
        "--optimizer", "adam", "--update-chunk", "32",
        "initialization:create-actor", "--initialization.env", "CartPole-v1",
        "--initialization.model", "zoorkhaneh.models.mlp",
    ])
    assert args.p == float(value)
    assert args.database == "test-db" and args.update_chunk == 32
    assert args.capacity == 8 and args.seed is None


@pytest.mark.parametrize("address", ["0.0.0.0", "host:0", "host:65536", "host:nope", ":64021"])
@pytest.mark.parametrize("config", [PlayConfig, CollectConfig])
def test_bad_experience_address(config, address):
    with pytest.raises(ValidationError, match="expected host:port"):
        config(address=address)


def test_valid_experience_addresses():
    from zoorkhaneh.network import parse_address

    assert parse_address("example.org:64021") == ("example.org", 64021)
    assert parse_address("[::1]:64021") == ("::1", 64021)

"""Explicit experiment choices for tests, not runtime defaults."""

from zoorkhaneh.config import TrainConfig, parse_config

SETTINGS = {
    "env": "CartPole-v1",
    "model": "zoorkhaneh.models.mlp",
    "envs": 8,
    "device": "cpu",
    "steps": 1_000_000,
    "lane_capacity": 125_000,
    "batch_size": 128,
    "gamma": 0.99,
    "lr": 0.003,
    "optimizer": "adam",
    "collect_chunk": 32,
    "update_chunk": 128,
    "publish_seconds": 1.0,
    "log_seconds": 2.0,
}


def make_config(**kwargs) -> TrainConfig:
    return TrainConfig(**(SETTINGS | kwargs))


def train_argv(argv: list[str], *, omit: tuple[str, ...] = ()) -> list[str]:
    supplied = {arg.split("=", 1)[0] for arg in argv if arg.startswith("--")}
    explicit = []
    for field, value in SETTINGS.items():
        flag = "--" + field.replace("_", "-")
        if flag not in supplied and field not in omit:
            explicit.extend((flag, str(value)))
    return explicit + argv


def parse_training(argv: list[str]) -> TrainConfig:
    return parse_config(TrainConfig, train_argv(argv))

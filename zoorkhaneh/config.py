"""Typed configuration shared by the trainer and its research commands."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import tyro

type Device = Literal["cpu", "gpu"]
CLI_MARKERS = (tyro.conf.FlagCreatePairsOff, tyro.conf.DisallowNone)


def parse_config[T](schema: type[T], argv: Sequence[str] | None = None) -> T:
    return tyro.cli(schema, args=argv, config=CLI_MARKERS)


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    """Asynchronous CPU collection and device-resident discrete learning."""

    env: str = "CartPole-v1"
    # Importable Python module exposing make_policy(observation_space, num_actions).
    model: str = "zoorkhaneh.models.mlp"
    envs: int = 8
    device: Device = "gpu"
    steps: int = 1_000_000
    # Exact update budget on frozen replay.
    offline_updates: int | None = None
    capacity: int = 1_000_000
    # Experimental in-place JAX Ref replay; compare against donated arrays.
    mutable_replay: bool = False
    # Preload a transition archive. Repeat to combine files.
    load_replay: tyro.conf.UseAppendAction[tuple[str, ...]] = ()
    # Save the final replay as an NPZ archive.
    save_replay: str | None = None
    # Full learner/replay checkpoint; periodic and on normal completion.
    checkpoint_path: str | None = None
    checkpoint_every: int = 10000
    resume: str | None = None
    # Warm-start published weights only, with a fresh optimizer and replay.
    init_actor: str | None = None
    batch_size: int = 128
    warmup: int = 1024
    gamma: float = 0.99
    lr: float = 0.003
    optimizer: Literal["adam", "sgd"] = "adam"
    epsilon: float = 0.1
    seed: int | None = None
    collect_chunk: int = 32
    update_chunk: int = 128
    publish_seconds: float = 1.0
    # Optional atomically replaced actor-only snapshot for an independent viewer.
    actor_path: str | None = None
    log_seconds: float = 2.0
    # Evaluation interval in environment steps (online) or updates (offline).
    eval_every: int = 5000
    eval_episodes: int = 10
    wandb: bool = False
    wandb_project: str = "zoorkhaneh"
    wandb_name: str | None = None

    def __post_init__(self) -> None:
        for name in ("envs", "steps", "capacity", "batch_size", "collect_chunk", "update_chunk"):
            value = getattr(self, name)
            if value < 1:
                raise ValueError(f"{name}: expected a positive integer, got {value}")
        if self.capacity % self.envs:
            raise ValueError(f"capacity ({self.capacity}) must be divisible by envs ({self.envs})")
        if self.capacity // self.envs < 3:
            raise ValueError(f"capacity: expected at least 3 nodes per environment ({3 * self.envs} total), got {self.capacity}")
        if 2**31 <= self.capacity:
            raise ValueError(f"capacity: must fit in signed int32, got {self.capacity}")
        for name in ("warmup", "checkpoint_every", "eval_every", "eval_episodes"):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name}: expected a nonnegative integer, got {value}")
        for name in ("gamma", "epsilon"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name}: expected a value in [0, 1], got {value}")
        for name in ("lr", "publish_seconds", "log_seconds"):
            value = getattr(self, name)
            if not (isfinite(value) and 0 < value):
                raise ValueError(f"{name}: expected a finite positive value, got {value}")
        if self.resume is not None and (self.load_replay or self.init_actor is not None):
            raise ValueError("--resume cannot be combined with --load-replay or --init-actor")
        if self.offline_updates is not None and self.actor_path is not None:
            raise ValueError("--actor-path currently requires online collection")
        if self.offline_updates is not None and (
            self.offline_updates < 1 or not (self.load_replay or self.resume)
        ):
            raise ValueError(
                "--offline-updates requires a positive budget and --load-replay"
            )

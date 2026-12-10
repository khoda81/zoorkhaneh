"""Typed configuration shared by the trainer and its research commands."""

from collections.abc import Sequence
from typing import Annotated, Literal

import tyro
from pydantic import ConfigDict, Field, NonNegativeInt, PositiveInt
from pydantic.dataclasses import dataclass

type Device = Literal["cpu", "gpu"]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
PositiveFinite = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Seed = Annotated[int, Field(ge=0, lt=2**32)]
Capacity = Annotated[int, Field(gt=0, lt=2**31)]
CONFIG = ConfigDict(strict=True, extra="forbid", validate_default=True)
CLI_MARKERS = (tyro.conf.FlagCreatePairsOff, tyro.conf.DisallowNone)


def parse_config[T](schema: type[T], argv: Sequence[str] | None = None) -> T:
    return tyro.cli(schema, args=argv, config=CLI_MARKERS)


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class TrainConfig:
    """Asynchronous CPU collection and device-resident discrete learning."""

    env: str
    # Importable Python module exposing make_policy(observation_space, num_actions).
    model: str
    envs: PositiveInt = 1
    device: Device | None = None
    # Required for online collection; unused in offline mode.
    steps: PositiveInt | None = None
    # Exact update budget on frozen replay.
    offline_updates: PositiveInt | None = None
    capacity: Capacity
    # Experimental in-place JAX Ref replay; compare against donated arrays.
    mutable_replay: bool = False
    # TODO: remove after interactive replay management is implemented.
    # Preload a transition archive. Repeat to combine files.
    load_replay: tyro.conf.UseAppendAction[tuple[str, ...]] = ()
    # TODO: remove after interactive replay management is implemented.
    # Save the final replay as an NPZ archive.
    save_replay: str | None = None
    # Full learner/replay checkpoint; periodic and on normal completion.
    checkpoint_path: str | None = None
    checkpoint_every: NonNegativeInt = 0
    resume: str | None = None
    # Warm-start published weights only, with a fresh optimizer and replay.
    init_actor: str | None = None
    batch_size: PositiveInt
    temporal_size: PositiveInt = 1
    # Discount defines the return objective; choose it explicitly.
    gamma: Probability
    lr: PositiveFinite
    optimizer: Literal["adam", "sgd"]
    seed: Seed | None = None
    # TODO: move execution cadence and publication/logging into runtime scheduling/hooks.
    collect_chunk: PositiveInt
    update_chunk: PositiveInt
    publish_seconds: PositiveFinite
    # Optional atomically replaced actor-only snapshot for an independent viewer.
    actor_path: str | None = None
    log_seconds: PositiveFinite
    # Evaluation interval in environment steps (online) or updates (offline).
    eval_every: NonNegativeInt = 0
    eval_episodes: NonNegativeInt = 0
    wandb: bool = False
    wandb_project: str = "zoorkhaneh"
    wandb_name: str | None = None

    def __post_init__(self) -> None:
        # Pydantic has validated the individual fields before this hook.
        if self.offline_updates is None and self.steps is None:
            raise ValueError("online training requires --steps")
        if self.capacity % self.envs:
            raise ValueError(f"capacity ({self.capacity}) must be divisible by envs ({self.envs})")
        if self.capacity // self.envs < 3:
            raise ValueError(f"capacity: expected at least 3 nodes per environment ({3 * self.envs} total), got {self.capacity}")
        if self.resume is not None and (self.load_replay or self.init_actor is not None):
            raise ValueError("--resume cannot be combined with --load-replay or --init-actor")
        if self.offline_updates is not None and self.actor_path is not None:
            raise ValueError("--actor-path currently requires online collection")
        if self.offline_updates is not None and not (self.load_replay or self.resume):
            raise ValueError("--offline-updates requires --load-replay or --resume")

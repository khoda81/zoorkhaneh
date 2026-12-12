"""Parse configuration once, then run the Python-owned learner."""

from __future__ import annotations

import os
import sys
from dataclasses import field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import PositiveInt
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import (
    CONFIG,
    Capacity,
    Device,
    PositiveFinite,
    Probability,
    Seed,
    parse_config,
)

if TYPE_CHECKING:
    from zoorkhaneh.engine.trainer import Trainer

from scripts import configure_xla
from scripts.build_native import load_native


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class LoadActor:
    """Load an existing trusted actor snapshot."""
    path: Path
    env: str | None = None


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class CreateActor:
    """Obtain space metadata from Gymnasium and initialize a fresh actor."""
    env: str
    model: str


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class TrainerConfig:
    initialization: LoadActor | CreateActor
    capacity: Capacity
    batch_size: PositiveInt
    temporal_size: PositiveInt = 1
    gamma: Probability
    lr: PositiveFinite
    optimizer: Literal["adam", "sgd"]
    seed: Seed | None = None
    device: Device | None = None
    mutable_replay: bool = False


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class DaemonConfig(TrainerConfig):
    uri: str = "http://127.0.0.1:3000"
    database: str = field(default_factory=lambda: os.getenv("ZOORKHANEH_DATABASE", "zoorkhaneh"))
    experience_addr: str = field(default_factory=lambda: os.getenv("ZOORKHANEH_EXPERIENCE_ADDR", "127.0.0.1:8081"))
    policy_addr: str = field(default_factory=lambda: os.getenv("ZOORKHANEH_POLICY_ADDR", "127.0.0.1:8080"))
    update_chunk: PositiveInt = 1


def create_trainer(args: TrainerConfig) -> tuple[Trainer, str, TrainerConfig]:
    """Return validated startup settings alongside the live trainer."""
    import gymnasium as gym
    import jax
    import numpy as np
    import optax
    from zoorkhaneh import actor_io
    from zoorkhaneh.engine import replay
    from zoorkhaneh.engine.replay_runtime import HeadReplay
    from zoorkhaneh.engine.trainer import Policy, Trainer
    from zoorkhaneh.model import ModelSpec, actor_environment
    from zoorkhaneh.observation import ObservationCodec
    from zoorkhaneh.rng import resolve_seed

    args = replace(args, seed=resolve_seed(args.seed))
    print(f"seed={args.seed}", flush=True)
    cpu = jax.devices("cpu")[0]
    device = jax.devices(args.device)[0]
    initialization = args.initialization
    if isinstance(initialization, LoadActor):
        source = actor_io.load(initialization.path, cpu, legacy_gamma=args.gamma)
        env_id, spec = actor_environment(source.env, initialization.env), source.model
        if initialization.env is not None:
            env = gym.make(env_id)
            try:
                spec.validate_environment(env)
            finally:
                env.close()
        definition = spec.build()
        params = jax.device_put(source.snapshot.actor, device)
    else:
        env_id = initialization.env
        env = gym.make(env_id)
        try:
            if (not isinstance(env.action_space, gym.spaces.Discrete)
                    or env.action_space.start != 0):
                raise ValueError("native trainer requires zero-based discrete actions")
            spec = ModelSpec.from_space(initialization.model, env.observation_space, int(env.action_space.n))
        finally:
            env.close()
        definition = spec.build()
        with jax.default_device(device):
            init_key = jax.random.fold_in(jax.random.key(args.seed), 1)
            params = definition.init(init_key)

    observation_spec = spec.storage_spec()
    # Reject unsupported wire dtypes/shapes before opening the server.
    ObservationCodec(observation_spec).header(spec.num_actions)
    optimizer = optax.adam(args.lr) if args.optimizer == "adam" else optax.sgd(args.lr)
    with jax.default_device(device):
        storage = replay.flat_init(args.capacity, observation_spec, (), np.int32)
        trainer = Trainer(
            Policy(spec, definition, params), optimizer, optimizer.init(params),
            HeadReplay(storage,
                       seed=args.seed, mutable=args.mutable_replay), jax.random.key(args.seed),
            gamma=args.gamma, batch_size=args.batch_size, temporal_size=args.temporal_size,
        )
    return trainer, env_id, args


def main() -> None:
    config = parse_config(DaemonConfig)
    configure_xla()
    native = load_native()
    trainer, env_id, config = create_trainer(config)
    from zoorkhaneh import actor_io
    from zoorkhaneh.collectors.gymnasium import ActorSnapshot
    from zoorkhaneh.engine.scheduler import run
    from zoorkhaneh.observation import ObservationCodec

    spec = trainer.policy.spec
    io = None
    try:
        io = native.Io(config.uri, config.database, config.experience_addr, config.policy_addr,
                       ObservationCodec(spec.storage_spec()).schema, spec.num_actions, trainer.replay.capacity)
        run(trainer, io, config,
            lambda version, params: actor_io.dumps(env_id, spec, ActorSnapshot(version, params, config.gamma)),
            native.PolicyBytes)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise SystemExit(130) from None
    finally:
        if io is not None:
            io.close()


if __name__ == "__main__":
    main()

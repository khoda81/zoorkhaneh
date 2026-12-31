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
class Resume:
    """Resume policy, optimizer, random streams, counters and replay together."""
    path: Path


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class TrainerConfig:
    initialization: LoadActor | CreateActor | Resume
    capacity: Capacity
    batch_size: PositiveInt
    temporal_size: PositiveInt = 1
    p: Probability
    """Discount probability 1 - gamma. AIM requires 0 < p <= 1."""
    lr: PositiveFinite
    optimizer: Literal["adam", "sgd"]
    seed: Seed | None = None
    device: Device | None = None
    mutable_replay: bool = False
    load_replay: Path | None = None

    def __post_init__(self):
        if self.p == 0:
            raise ValueError("AIM requires a positive discount probability p")
        if self.load_replay is not None and isinstance(self.initialization, Resume):
            raise ValueError("a checkpoint already includes replay")


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class DaemonConfig(TrainerConfig):
    uri: str = "http://127.0.0.1:3000"
    database: str = field(default_factory=lambda: os.getenv("ZOORKHANEH_DATABASE", "zoorkhaneh"))
    experience_addr: str = field(default_factory=lambda: os.getenv("ZOORKHANEH_EXPERIENCE_ADDR", "127.0.0.1:64021"))
    policy_addr: str = field(default_factory=lambda: os.getenv("ZOORKHANEH_POLICY_ADDR", "127.0.0.1:10155"))
    update_chunk: PositiveInt = 1
    # Write at a safe update boundary on Ctrl+C.
    checkpoint: Path | None = None
    save_replay: Path | None = None

    def __post_init__(self):
        super().__post_init__()
        outputs = [p.resolve() for p in (self.checkpoint, self.save_replay) if p is not None]
        if len(set(outputs)) != len(outputs):
            raise ValueError("checkpoint and replay require distinct output paths")
        if isinstance(self.initialization, LoadActor) and self.initialization.path.resolve() in outputs:
            raise ValueError("cannot overwrite an input actor with a different artifact")
        if isinstance(self.initialization, Resume) and self.save_replay and self.initialization.path.resolve() == self.save_replay.resolve():
            raise ValueError("cannot overwrite an input checkpoint with replay")
        if self.load_replay and self.checkpoint and self.load_replay.resolve() == self.checkpoint.resolve():
            raise ValueError("cannot overwrite input replay with a checkpoint")

    def validate_model_source(self, spec):
        if spec.source_sha256 is not None:
            source = Path(spec.module).resolve()
            if any(path is not None and path.resolve() == source
                   for path in (self.checkpoint, self.save_replay)):
                raise ValueError("cannot overwrite model source with an archive")


def create_trainer[C: TrainerConfig](args: C) -> tuple[Trainer, str, C]:
    """Return validated startup settings alongside the live trainer."""
    import gymnasium as gym
    import jax
    import numpy as np
    import optax
    from zoorkhaneh import actor_io, checkpoint
    from zoorkhaneh.engine import learner
    from zoorkhaneh.engine.replay_runtime import HeadReplay
    from zoorkhaneh.engine.trainer import Trainer
    from zoorkhaneh.model import ModelSpec, actor_environment
    from zoorkhaneh.observation import ObservationCodec
    from zoorkhaneh.rng import resolve_seed

    seed = resolve_seed(args.seed)
    args = replace(args, seed=seed)
    print(f"seed={args.seed}", flush=True)
    cpu = jax.devices("cpu")[0]
    device = jax.devices(args.device)[0]
    optimizer = optax.adam(args.lr) if args.optimizer == "adam" else optax.sgd(args.lr)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optimizer)
    initialization = args.initialization
    if isinstance(initialization, Resume):
        trainer, env_id = checkpoint.load(initialization.path, args, optimizer, device)
        if isinstance(args, DaemonConfig):
            args.validate_model_source(trainer.spec)
        return trainer, env_id, args
    if isinstance(initialization, LoadActor):
        source = actor_io.load(initialization.path, cpu)
        env_id, spec = actor_environment(source.env, initialization.env), source.model
        if initialization.env is not None:
            env = gym.make(env_id)
            try:
                spec.validate_environment(env)
            finally:
                env.close()
    else:
        env_id = initialization.env
        env = gym.make(env_id)
        try:
            if (not isinstance(env.action_space, gym.spaces.Discrete)
                    or env.action_space.start != 0):
                raise ValueError("native trainer requires zero-based discrete actions")
            spec = ModelSpec.from_space(initialization.model, env.observation_space, int(env.action_space.n), context_size=args.batch_size * args.temporal_size)
        finally:
            env.close()
    if isinstance(args, DaemonConfig):
        args.validate_model_source(spec)

    observation_spec = spec.storage_spec()
    # Reject unsupported wire dtypes/shapes before opening the server.
    ObservationCodec(observation_spec).header(spec.num_actions)
    with jax.default_device(device):
        key = jax.random.key(seed)
        if isinstance(initialization, LoadActor):
            actor = source.snapshot.actor
            if actor.p != args.p:
                raise ValueError("the actor's Bellman targets require the same p")
            if spec.context_size != args.batch_size * args.temporal_size:
                raise ValueError("actor context size must match batch_size * temporal_size")
            policy = jax.device_put(actor, device)
        else:
            init_key, key = jax.random.split(key)
            policy = spec.build(init_key, p=args.p)
        state = learner.State(policy, learner.init_optimizer(optimizer, policy), key)
        if args.load_replay is None:
            memory = HeadReplay.empty(args.capacity, observation_spec, (), np.int32,
                                      seed=seed, device=device, mutable=args.mutable_replay)
        else:
            memory = checkpoint.load_replay(args.load_replay, env_id, spec, args, device)
        trainer = Trainer(
            spec, state, optimizer, memory,
            batch_size=args.batch_size, temporal_size=args.temporal_size,
        )
    return trainer, env_id, args


def main() -> None:
    config = parse_config(DaemonConfig)
    configure_xla()
    native = load_native()
    trainer, env_id, config = create_trainer(config)
    from zoorkhaneh import actor_io, checkpoint
    from zoorkhaneh.collectors.gymnasium import ActorSnapshot
    from zoorkhaneh.engine.scheduler import run
    from zoorkhaneh.observation import ObservationCodec

    spec = trainer.spec
    io = None
    try:
        io = native.Io(config.uri, config.database, config.experience_addr, config.policy_addr,
                       ObservationCodec(spec.storage_spec()).schema, spec.num_actions, trainer.replay.capacity)
        run(trainer, io, config,
            lambda version, policy: actor_io.dumps(env_id, spec, ActorSnapshot(version, policy)),
            native.PolicyBytes)
        # The scheduler only returns after a requested, orderly shutdown.
        io.close()
        io = None
        if config.checkpoint:
            checkpoint.save(config.checkpoint, trainer, env_id, config)
            print(f"saved checkpoint {config.checkpoint}", flush=True)
        if config.save_replay:
            checkpoint.save_replay(config.save_replay, trainer, env_id)
            print(f"saved replay {config.save_replay}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if io is not None:
            io.close()
    print("interrupted", file=sys.stderr)
    raise SystemExit(130)


if __name__ == "__main__":
    main()

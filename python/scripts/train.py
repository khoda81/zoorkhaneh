"""Launch the Rust runtime and construct its Python trainer on demand."""

from __future__ import annotations

import os
import sys
import sysconfig
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import tyro
from pydantic import PositiveInt
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import (
    CONFIG,
    Device,
    LaneCapacity,
    PositiveFinite,
    Probability,
    Seed,
    parse_config,
)

if TYPE_CHECKING:
    from zoorkhaneh.engine.trainer import Trainer

from scripts import configure_xla
from scripts.control_bindings import generate_bindings


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class LoadActor:
    """Load an existing trusted actor snapshot."""
    path: Path


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class CreateActor:
    """Obtain space metadata from Gymnasium and initialize a fresh actor."""
    env: str
    model: str


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class OfflineConfig:
    initialization: LoadActor | CreateActor
    load_replay: tyro.conf.UseAppendAction[tuple[str, ...]] = ()
    lane_capacity: LaneCapacity
    batch_size: PositiveInt
    temporal_size: PositiveInt = 1
    gamma: Probability
    lr: PositiveFinite
    optimizer: Literal["adam", "sgd"]
    seed: Seed
    device: Device | None = None
    mutable_replay: bool = False


def create_trainer(argv: list[str]) -> tuple[Trainer, str]:
    trainer, env_id, _ = create_trainer_with_config(argv)
    return trainer, env_id


def create_trainer_with_config(argv: list[str]) -> tuple[Trainer, str, OfflineConfig]:
    """Return validated startup settings alongside the live trainer."""
    import gymnasium as gym
    import jax
    import numpy as np
    import optax
    from zoorkhaneh import actor_io, replay_io
    from zoorkhaneh.engine import replay
    from zoorkhaneh.engine.replay_runtime import HeadReplay
    from zoorkhaneh.engine.trainer import Policy, Trainer
    from zoorkhaneh.model import ModelSpec

    args = parse_config(OfflineConfig, argv)
    cpu = jax.devices("cpu")[0]
    device = jax.devices(args.device)[0]
    initialization = args.initialization
    if isinstance(initialization, LoadActor):
        source = actor_io.load(initialization.path, cpu)
        env_id, spec = source.env, source.model
        definition = spec.build()
        params = jax.device_put(source.snapshot.actor, device)
    else:
        env_id = initialization.env
        env = gym.make(env_id)
        try:
            if (not isinstance(env.observation_space, gym.spaces.Box)
                    or not isinstance(env.action_space, gym.spaces.Discrete)
                    or env.action_space.start != 0):
                raise ValueError("native trainer requires Box observations and zero-based discrete actions")
            spec = ModelSpec.from_space(initialization.model, env.observation_space, int(env.action_space.n))
        finally:
            env.close()
        definition = spec.build()
        with jax.default_device(device):
            init_key = jax.random.fold_in(jax.random.key(args.seed), 1)
            params = definition.init(init_key)

    optimizer = optax.adam(args.lr) if args.optimizer == "adam" else optax.sgd(args.lr)
    batches = [replay_io.load(path, env_id) for path in args.load_replay]
    with jax.default_device(device):
        # Import the existing portable archive, then discard legacy writer metadata.
        if batches:
            batch = replay.Batch(*(np.concatenate(xs) for xs in zip(*batches)))
            initial = np.zeros((1, *spec.obs_shape), np.float32)
            seeded = replay_io.seed(
                initial, args.lane_capacity, batch, action_dim=spec.num_actions,
                discrete=True, device=device,
            )
            storage = replay.FlatReplay(seeded.index.edge, seeded.storage)
        else:
            storage = replay.flat_init(args.lane_capacity, spec.obs_shape, (), np.int32)
        trainer = Trainer(
            Policy(spec, definition, params), optimizer, optimizer.init(params),
            HeadReplay(storage,
                       seed=args.seed, mutable=args.mutable_replay), jax.random.key(args.seed),
            gamma=args.gamma, batch_size=args.batch_size, temporal_size=args.temporal_size,
        )
    return trainer, env_id, args


def append_experience(replay, frames: list[tuple[int, bytes | None, int, int, float]]) -> None:
    """Decode validated TCP events in order; None payload denotes a close."""
    import numpy as np
    from zoorkhaneh.experience import Message, Transition

    shape = replay.storage.storage.obs.shape[1:]
    replay.append(
        (stream, None if obs is None else
         Message(np.frombuffer(obs, dtype="<f4").reshape(shape),
                 None if edge == 0 else Transition(np.int32(action), np.float32(reward), edge == 2)))
        for stream, obs, edge, action, reward in frames
    )


def policy_bytes(trainer: Trainer, env_id: str, version: int) -> bytes:
    from zoorkhaneh import actor_io
    from zoorkhaneh.collectors.gymnasium import ActorSnapshot

    snapshot = trainer.policy_snapshot()
    return actor_io.dumps(env_id, snapshot.spec, ActorSnapshot(version, snapshot.params))


def save_actor(trainer: Trainer, env_id: str, path: str, version: int) -> None:
    from zoorkhaneh import actor_io
    from zoorkhaneh.collectors.gymnasium import ActorSnapshot

    snapshot = trainer.policy_snapshot()
    actor_io.save(path, env_id, snapshot.spec, ActorSnapshot(version, snapshot.params))


def main() -> None:
    configure_xla()
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYO3_PYTHON"] = sys.executable
    # Embedded CPython must see the active uv environment and its .pth paths.
    env["PYTHONPATH"] = os.pathsep.join(str(Path(p or ".").resolve()) for p in sys.path)
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir and sys.platform.startswith("linux"):
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (libdir, env.get("LD_LIBRARY_PATH")) if p
        )
    elif libdir and sys.platform == "darwin":
        env["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (libdir, env.get("DYLD_FALLBACK_LIBRARY_PATH")) if p
        )
    args = sys.argv[1:]
    if args and args[0] == "--control":
        generate_bindings(root, env)
        manifest = root / "rust/control/Cargo.toml"
        package = "zoorkhaneh-daemon"
        args = args[1:]
    else:
        manifest = root / "Cargo.toml"
        package = "zoorkhaneh-runtime"
    command = [
        "cargo", "run", "--locked", "--release", "--manifest-path", str(manifest),
        "-p", package, "--", *args,
    ]
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()

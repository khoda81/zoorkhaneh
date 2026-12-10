"""Construction and persistence for the embedded offline trainer.

The Rust executable owns scheduling; the actual Trainer is returned unchanged.
"""

import argparse

import jax
import numpy as np
import optax

from . import actor_io, replay_io
from .collectors.gymnasium import ActorSnapshot
from .engine import replay
from .engine.replay_runtime import ReplayRuntime
from .engine.trainer import Policy, Trainer


def create_trainer(argv: list[str]) -> tuple[Trainer, str]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-actor", required=True)
    parser.add_argument("--load-replay", action="append", required=True)
    parser.add_argument("--lane-capacity", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--temporal-size", type=int, default=1)
    parser.add_argument("--gamma", type=float, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--optimizer", choices=("adam", "sgd"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"))
    parser.add_argument("--mutable-replay", action="store_true")
    args = parser.parse_args(argv)
    if not 2 <= args.lane_capacity < 2**31:
        parser.error("lane capacity must be in [2, 2**31)")
    if args.batch_size <= 0 or args.temporal_size <= 0:
        parser.error("batch and temporal sizes must be positive")
    if not 0 <= args.gamma <= 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("gamma must be in [0, 1] and lr must be positive and finite")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")

    cpu = jax.devices("cpu")[0]
    device = jax.devices(args.device)[0]
    source = actor_io.load(args.init_actor, cpu)
    spec = source.model
    definition = spec.build()
    optimizer = optax.adam(args.lr) if args.optimizer == "adam" else optax.sgd(args.lr)
    batches = [replay_io.load(path, source.env) for path in args.load_replay]
    batch = replay.Batch(*(np.concatenate(xs) for xs in zip(*batches)))
    with jax.default_device(device):
        # A single frozen stream; no live environment or collection workers.
        initial = np.zeros((1, *spec.obs_shape), np.float32)
        storage = replay_io.seed(
            initial, args.lane_capacity, batch, action_dim=spec.num_actions,
            discrete=True, device=device,
        )
        params = jax.device_put(source.snapshot.actor, device)
        trainer = Trainer(
            Policy(spec, definition, params), optimizer, optimizer.init(params),
            ReplayRuntime(storage, mutable=args.mutable_replay), jax.random.key(args.seed),
            gamma=args.gamma, batch_size=args.batch_size, temporal_size=args.temporal_size,
        )
    return trainer, source.env


def save_actor(trainer: Trainer, env_id: str, path: str, version: int) -> None:
    snapshot = trainer.policy_snapshot()
    actor_io.save(path, env_id, snapshot.spec, ActorSnapshot(version, snapshot.params))

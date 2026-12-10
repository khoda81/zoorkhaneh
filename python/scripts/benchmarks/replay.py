"""Device replay sampling/insert and fused learner throughput (no simulator)."""

from time import perf_counter

import gymnasium as gym
import jax
import jax.numpy as jnp
import optax
from pydantic import PositiveInt
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import (
    CONFIG,
    Device,
    LaneCapacity,
    PositiveFinite,
    Probability,
    parse_config,
)
from zoorkhaneh.engine import learner, replay
from zoorkhaneh.models.mlp import make_policy


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class ReplayBenchmarkConfig:
    gamma: Probability
    lr: PositiveFinite
    device: Device
    lane_capacity: LaneCapacity
    lanes: PositiveInt
    batch_size: PositiveInt
    temporal_size: PositiveInt = 1
    chunk: PositiveInt
    iterations: PositiveInt
    update_chunk: PositiveInt
    learner_updates: PositiveInt | None = None

    def __post_init__(self):
        if self.learner_updates is not None and self.learner_updates % self.update_chunk:
            raise ValueError("learner-updates must be divisible by update-chunk")


def main() -> None:
    args = parse_config(ReplayBenchmarkConfig)
    total_updates = (
        args.iterations * args.update_chunk
        if args.learner_updates is None
        else args.learner_updates
    )
    device = jax.devices(args.device)[0]
    with jax.default_device(device):
        s = jnp.zeros((args.lanes, 33), jnp.float32)
        memory = replay.init(s, args.lane_capacity, (), jnp.int32)
        shape = (args.chunk, args.lanes)
        key = jax.random.key(0)
        closed = jax.random.bernoulli(key, 0.01, shape)
        steps = replay.Step(
            jnp.zeros(shape, jnp.int32),
            jnp.ones(shape),
            jnp.zeros((*shape, 33)),
            closed,
            jnp.zeros(shape, bool),
            jnp.ones(shape, bool),
        )
        model = make_policy(gym.spaces.Box(-jnp.inf, jnp.inf, (33,)), 6)
        opt = optax.adam(args.lr)
        state = learner.init(model, opt, key)
        update = learner.compile_updates(
            model, opt, args.gamma, args.batch_size, args.update_chunk, args.temporal_size
        )
        # Populate the ring before timing. Compilation excluded.
        for _ in range((args.lane_capacity + args.chunk - 1) // args.chunk):
            memory = replay.append_many(memory, steps)
        jax.block_until_ready(memory)
        start = perf_counter()
        for _ in range(args.iterations):
            memory = replay.append_many(memory, steps)
        jax.block_until_ready(memory)
        print(
            "insert transitions/s",
            args.iterations * args.chunk * args.lanes / (perf_counter() - start),
        )

        @jax.jit
        def draws(key, memory):
            return jax.lax.scan(
                lambda k, _: replay.sample(memory, k, args.batch_size, args.temporal_size),
                key,
                None,
                length=16,
            )

        jax.block_until_ready(draws(key, memory))
        start = perf_counter()
        for _ in range(args.iterations):
            key, batches = draws(key, memory)
        jax.block_until_ready((key, batches))
        print("sample batches/s", args.iterations * 16 / (perf_counter() - start))
        # Warm up the selected executable, then restore identical initial
        # optimizer/PRNG state for every scan length before the timed run.
        warm_state, warm_metrics = update(state, memory)
        jax.block_until_ready((warm_state, warm_metrics))
        del warm_state, warm_metrics
        start = perf_counter()
        for _ in range(total_updates // args.update_chunk):
            state, metrics = update(state, memory)
        jax.block_until_ready((state, metrics))
        elapsed = perf_counter() - start
        print("update chunk", args.update_chunk)
        print("learner updates", total_updates)
        print("learner updates/s", total_updates / elapsed)
        print("learner samples/s", total_updates * args.batch_size * args.temporal_size / elapsed)


if __name__ == "__main__":
    main()

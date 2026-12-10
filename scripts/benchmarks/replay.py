"""Device replay sampling/insert and fused learner throughput (no simulator)."""

import argparse
from time import perf_counter

import gymnasium as gym
import jax
import jax.numpy as jnp
import optax

from zoorkhaneh.engine import learner, replay
from zoorkhaneh.models.mlp import make_policy


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gamma", type=float, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--device", choices=("cpu", "gpu"), required=True)
    p.add_argument("--lane-capacity", type=int, required=True)
    p.add_argument("--lanes", type=int, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--temporal-size", type=int, default=1)
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--iterations", type=int, required=True)
    p.add_argument("--update-chunk", type=int, required=True)
    p.add_argument(
        "--learner-updates",
        type=int,
        default=None,
        help="total timed updates; default iterations * update-chunk",
    )
    args = p.parse_args()
    if args.update_chunk <= 0 or args.iterations <= 0:
        p.error("update-chunk and iterations must be positive")
    total_updates = (
        args.iterations * args.update_chunk
        if args.learner_updates is None
        else args.learner_updates
    )
    if total_updates <= 0 or total_updates % args.update_chunk:
        p.error("learner-updates must be positive and divisible by update-chunk")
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

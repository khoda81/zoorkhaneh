"""Device replay sampling/insert and fused learner throughput (no simulator)."""
import argparse
from time import perf_counter

import jax
import jax.numpy as jnp
import optax

from zoorkhaneh import replay, rmrl, learner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--capacity", type=int, default=1_000_000)
    p.add_argument("--lanes", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--mode", choices=("double", "single"), default="double")
    p.add_argument("--detach-regret", action="store_true")
    args = p.parse_args()
    device = jax.devices(args.device)[0]
    with jax.default_device(device):
        s = jnp.zeros((args.lanes, 33), jnp.float32)
        memory = replay.init(s, args.capacity, (6,))
        shape = (args.chunk, args.lanes)
        key = jax.random.key(0)
        closed = jax.random.bernoulli(key, .01, shape)
        steps = replay.Step(jnp.zeros((*shape, 6)), jnp.ones(shape),
                            jnp.zeros((*shape, 33)), closed,
                            jnp.zeros(shape, bool), jnp.zeros((*shape, 33)))
        model = rmrl.Model(33, 6, False)
        opt = optax.adam(.003)
        state = learner.init(model, opt, key)
        update = learner.compile_updates(model, opt, .99, args.batch_size, 16, args.mode,
                                         detach_regret=args.detach_regret)
        # Populate the ring before timing. Compilation excluded.
        for _ in range((args.capacity // args.lanes + args.chunk - 1) // args.chunk):
            memory = replay.append_many(memory, steps)
        jax.block_until_ready(memory)
        start = perf_counter()
        for _ in range(args.iterations):
            memory = replay.append_many(memory, steps)
        jax.block_until_ready(memory)
        print("insert transitions/s", args.iterations*args.chunk*args.lanes/(perf_counter()-start))
        @jax.jit
        def draws(key, memory):
            return jax.lax.scan(lambda k, _: replay.sample(memory, k, args.batch_size),
                                key, None, length=16)
        jax.block_until_ready(draws(key, memory))
        start = perf_counter()
        for _ in range(args.iterations):
            key, batches = draws(key, memory)
        jax.block_until_ready((key, batches))
        print("sample batches/s", args.iterations*16/(perf_counter()-start))
        state, metrics = update(state, memory)
        jax.block_until_ready(state)
        start = perf_counter()
        for _ in range(args.iterations):
            state, metrics = update(state, memory)
        jax.block_until_ready(state)
        print("learner updates/s", args.iterations*16/(perf_counter()-start))


if __name__ == "__main__":
    main()

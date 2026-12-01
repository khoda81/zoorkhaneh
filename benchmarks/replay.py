"""Benchmark full sampling + payload gather, and CPU topology maintenance.

Run from repository root: python -m benchmarks.replay --device cuda
"""

import argparse
from time import perf_counter

import numpy as np
import torch
from gymnasium import spaces

from general_q.agents.replay_memory import ReplayMemory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--capacity", type=int, default=1_048_576)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--lanes", type=int, default=256)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(1)
    obs = spaces.Box(-1, 1, shape=(35,), dtype=np.float32)
    action = spaces.Box(-1, 1, shape=(6,), dtype=np.float32)
    replay = ReplayMemory(obs, action, args.capacity, device=device, lanes=args.lanes, seed=42)
    index = replay.index
    rng = np.random.default_rng(42)

    # Fill topology independently from payloads; all payload slots initialized
    # once because this benchmark measures gather, not environment collection.
    for tensor in replay.backend.storage.map.values():
        tensor.data.zero_()
    lanes = np.arange(args.lanes)
    index.append(lanes, initial=True)
    for _ in range(args.capacity // args.lanes + 8):
        resets = lanes[~index.open]
        index.append(resets, initial=True)
        index.append(lanes, initial=False, closed=rng.random(args.lanes) < 0.01)
    mask = torch.from_numpy(index.linked).to(device)
    dense = torch.from_numpy(np.stack(np.unravel_index(index.dense[:len(index)], index.shape))).to(device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def gather(source_row, lane):
        destination_row = (source_row + 1) % index.rows
        sample = replay.backend.storage[destination_row, lane]
        sample.map["observation"] = replay.backend.storage.map["new_observation"][source_row, lane]
        return sample

    def old_sample():
        rows, lanes = torch.where(mask)
        positions = torch.randperm(len(rows), device=device)[:args.batch_size]
        return gather(rows[positions], lanes[positions])

    def new_sample():
        return replay.sample(args.batch_size)

    def gpu_replacement_sample():
        positions = torch.randint(dense.shape[1], (args.batch_size,), device=device)
        return gather(*dense[:, positions].unbind(0))

    def cpu_replacement_sample():
        return replay.sample(args.batch_size, replace=True)

    def measure(fn):
        for _ in range(20):
            fn()
        sync()
        start = perf_counter()
        for _ in range(args.iterations):
            fn()
        sync()
        return (perf_counter() - start) * 1e6 / args.iterations

    print(f"{device}: {len(index):,} valid links / {args.capacity:,} slots, batch={args.batch_size}")
    results = {"scan + permute + gather": [], "CPU index + gather": []}
    for name, fn in (
        ("scan + permute + gather", old_sample),
        ("CPU index + gather", new_sample),
        ("CPU index + gather", new_sample),
        ("scan + permute + gather", old_sample),
    ):
        us = measure(fn)
        results[name].append(us)
        print(f"{name}: {us:.2f} us/batch")
    old, new = (np.mean(v) for v in results.values())
    print(f"Sampling speedup: {old / new:.2f}x")
    print("With replacement (TD3-style, fixed topology):")
    for name, fn in (
        ("device dense + gather", gpu_replacement_sample),
        ("CPU dense + gather", cpu_replacement_sample),
    ):
        print(f"{name}: {measure(fn):.2f} us/batch")
    start = perf_counter()
    for _ in range(args.iterations):
        index.append(lanes[~index.open], initial=True)
        index.append(lanes, initial=False, closed=rng.random(args.lanes) < 0.01)
    us = (perf_counter() - start) * 1e6 / args.iterations
    print(f"CPU index maintenance: {us:.2f} us/vector step ({args.lanes} transitions)")
    # Measure recording a vector step with device-native observations/actions,
    # CPU termination flags and a compact reset batch. Reset the index so
    # every lane starts with a valid predecessor.
    replay.clear()
    observations = torch.zeros((args.lanes, 35), device=device)
    actions = torch.zeros((args.lanes, 6), device=device)
    rewards = torch.zeros(args.lanes, device=device)
    replay.append_initial(observations)

    def record():
        closed = rng.random(args.lanes) < 0.01
        replay.append_step(
            actions, rewards, False, closed, observations,
            reset_observations=observations[:int(closed.sum())],
        )

    print(f"Vector recording: {measure(record):.2f} us/step ({args.lanes} transitions)")
    print("Synthetic payload; no optimizer or physics timings.")


if __name__ == "__main__":
    main()

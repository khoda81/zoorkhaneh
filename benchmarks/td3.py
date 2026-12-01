"""Isolated TD3 gradient-update throughput; no physics or replay writes."""

import argparse
from time import perf_counter

import torch

from general_q.agents import TD3, TransitionBatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--updates", type=int, default=256)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(1)
    n = args.batch_size
    torch.manual_seed(42)
    data = TransitionBatch(
        torch.randn(n, 33, device=device),
        torch.rand(n, 6, device=device) * 2 - 1,
        torch.randn(n, device=device),
        torch.rand(n, device=device) < 0.01,
        torch.randn(n, 33, device=device),
    )
    initial = TD3(33, 6, device=device, gamma=1)
    state = initial.state_dict()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    variants = [False, True, True, False] if device.type == "cuda" else [False, False]
    for fused in variants:
        model = TD3(33, 6, device=device, gamma=1, fused=fused)
        model.load_state_dict(state)
        torch.manual_seed(7)
        for _ in range(16):
            model.update(data)
        sync()
        start = perf_counter()
        for _ in range(args.updates):
            model.update(data)
        sync()
        elapsed = perf_counter() - start
        print(f"fused={fused}: {args.updates / elapsed:.1f} updates/s, "
              f"{elapsed * 1e3 / args.updates:.3f} ms/update")


if __name__ == "__main__":
    main()

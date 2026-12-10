"""Measure float32 reward-delta error on actual random-policy Gymnasium rollouts.

The reference is the float32 immediate reward received by the replay writer.
Compare per-episode rebasing with the new policy of rebasing only after
nonterminal truncation. One stream models one collector lane.
"""

import json

import gymnasium as gym
import numpy as np
import tyro
from pydantic import PositiveInt
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import CONFIG, Seed, parse_config


def reconstruct(rewards: np.ndarray, rebase: np.ndarray) -> tuple[np.ndarray, float]:
    """Sequential float32 prefix additions and adjacent subtractions."""
    reconstructed = np.empty_like(rewards)
    max_prefix = 0.0
    cuts = np.flatnonzero(rebase[:-1]) + 1
    for start, end in zip(np.r_[0, cuts], np.r_[cuts, len(rewards)]):
        prefix = np.empty(end - start + 1, np.float32)
        prefix[0] = 0
        np.cumsum(rewards[start:end], dtype=np.float32, out=prefix[1:])
        reconstructed[start:end] = np.diff(prefix)
        max_prefix = max(max_prefix, float(np.max(np.abs(prefix))))
    return reconstructed, max_prefix


def statistics(rewards: np.ndarray, reconstructed: np.ndarray, max_prefix: float) -> dict:
    error = reconstructed.astype(np.float64) - rewards.astype(np.float64)
    nonzero = rewards != 0
    return {
        "max_abs_prefix": max_prefix,
        "mean_abs_error": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_abs_error": float(np.max(np.abs(error))),
        "p99_abs_error": float(np.quantile(np.abs(error), 0.99)),
        "changed_fraction": float(np.mean(error != 0)),
        "nonzero_lost": int(np.count_nonzero(nonzero & (reconstructed == 0))),
    }


def probe(env_id: str, steps: int, seed: int) -> dict:
    env = gym.make(env_id)
    rewards = np.empty(steps, np.float32)
    terminated = np.empty(steps, bool)
    truncated = np.empty(steps, bool)
    try:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        for t in range(steps):
            _, reward, term, trunc, _ = env.step(env.action_space.sample())
            rewards[t] = reward
            terminated[t] = term
            truncated[t] = trunc
            if term or trunc:
                env.reset()
    finally:
        env.close()
    old_reset = terminated | truncated
    new_reset = truncated & ~terminated
    return {
        "env": env_id,
        "seed": seed,
        "steps": steps,
        "terminated": int(terminated.sum()),
        "truncated_only": int(new_reset.sum()),
        "mean_reward": float(rewards.mean(dtype=np.float64)),
        "old_per_episode": statistics(rewards, *reconstruct(rewards, old_reset)),
        "new_stream": statistics(rewards, *reconstruct(rewards, new_reset)),
    }


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class RewardPrecisionConfig:
    steps: PositiveInt
    seed: Seed
    env: tyro.conf.UseAppendAction[tuple[str, ...]] = ()

    def __post_init__(self):
        if not self.env:
            raise ValueError("at least one --env is required")


def main():
    args = parse_config(RewardPrecisionConfig)
    for env in args.env:
        print(json.dumps(probe(env, args.steps, args.seed)), flush=True)


if __name__ == "__main__":
    main()

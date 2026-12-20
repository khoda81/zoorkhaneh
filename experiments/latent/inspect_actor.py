"""Rescore trusted actors and measure action sensitivity to resampling the latent."""

import json
import sys
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np
from zoorkhaneh import actor_io


def control(file):
    policy = file.model.build()
    params = file.snapshot.actor
    infer = jax.jit(policy.sample_batch)
    envs = [gym.make(file.env) for _ in range(64)]
    obs = np.stack([env.reset(seed=810000 + i)[0] for i, env in enumerate(envs)])
    peak = obs[:, 0].copy()
    active = np.ones(len(envs), bool)
    scores = np.zeros(len(obs))
    wins = np.zeros(len(obs), bool)
    key = jax.random.key(810000)
    disagreement = decisions = 0
    try:
        while active.any():
            key, sub, other = jax.random.split(key, 3)
            action = np.asarray(infer(params, obs, sub))
            repeated = np.asarray(infer(params, obs, other))
            disagreement += int(np.sum((action != repeated) & active))
            decisions += int(active.sum())
            for i in np.flatnonzero(active):
                obs[i], r, d, t, _ = envs[i].step(int(action[i]))
                peak[i] = max(peak[i], obs[i, 0])
                scores[i] += r
                wins[i] = d
                active[i] = not (d or t)
    finally:
        for e in envs:
            e.close()
    result = {
        "returns": scores.tolist(),
        "wins": int(wins.sum()),
        "n": len(envs),
        "mean": float(scores.mean()),
        "action_disagreement": disagreement / decisions,
    }
    if file.env == "MountainCar-v0":
        result["mean_peak_position"] = float(peak.mean())
    return result


def sea_probabilities(policy):
    # All ten diagonal decisions must be correct. Integrate over z once for
    # episode sampling, and integrate each decision separately for step sampling.
    from experiments.latent.deepsea import RIGHT, SIZE

    obs = np.zeros((SIZE, SIZE, SIZE), np.float32)
    k = np.arange(SIZE)
    obs[k, k, k] = 1.0
    z = policy.sample_latents(jax.random.key(810000), (16384,), np.float32)
    all_obs = jax.vmap(policy.act, in_axes=(None, 0, None))
    grid = jax.jit(jax.vmap(all_obs, in_axes=(None, None, 0)))

    def measure(params):
        actions = np.asarray(grid(params, obs, z))
        correct = actions == RIGHT.diagonal()
        p = correct.mean(0)
        return {
            "episode_probability": float(correct.all(1).mean()),
            "step_probability": float(p.prod()),
            "right_probability": p.tolist(),
            "action_disagreement": float(np.mean(2 * p * (1 - p))),
        }

    return measure


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    for folder in map(Path, sys.argv[1:]):
        paths = sorted(folder.glob("*.npz"), key=lambda p: int(p.stem))

        def load(path):
            return actor_io.load(path, jax.devices("cpu")[0])

        last = load(paths[-1])
        if "DeepSea" in last.env:
            measure = sea_probabilities(last.model.build())
            result = {path.stem: measure(load(path).snapshot.actor) for path in paths}
            print(folder, result[paths[-1].stem], flush=True)
        else:
            result = control(last)
            print(
                folder, {k: v for k, v in result.items() if k != "returns"}, flush=True
            )
        (folder / "diagnostics.json").write_text(json.dumps(result) + "\n")

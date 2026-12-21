"""Score trusted live CartPole snapshots on common, independent resets."""

import json
import sys
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np
from zoorkhaneh import actor_io
from zoorkhaneh.algorithms.bellman import BellmanPolicy
from zoorkhaneh.experience import LINK_BIT, LINKED


def evaluate(file, episodes=100):
    actor = file.snapshot.actor
    sample = jax.jit(type(actor).sample_batch)
    envs = [gym.make("CartPole-v1") for _ in range(episodes)]
    returns = np.zeros(episodes)
    active = set(range(episodes))
    try:
        obs = np.stack([e.reset(seed=800000 + i)[0] for i, e in enumerate(envs)])
        key = jax.random.key(234)
        while active:
            key, sub = jax.random.split(key)
            actions = np.asarray(sample(actor, obs, sub))
            for i in list(active):
                obs[i], reward, terminal, timeout, _ = envs[i].step(int(actions[i]))
                returns[i] += reward
                if terminal or timeout:
                    active.remove(i)
    finally:
        for env in envs:
            env.close()

    result = {
        "model": file.model.module,
        "updates": file.snapshot.version,
        "mean": float(returns.mean()),
        "capped": int(np.sum(returns == 500)),
        "returns": returns.tolist(),
    }
    if isinstance(actor, BellmanPolicy):
        edge = np.asarray(actor.replay.edge)
        rows = np.flatnonzero(edge & LINK_BIT)
        actions = np.asarray(actor.replay.storage.act)[rows]
        rewards = np.asarray(actor.replay.storage.reward)[rows]
        errors = []
        if rows.size:
            solve = jax.jit(BellmanPolicy.solve)
            for z in [-1.0, 0.0, 1.0] if actor.latent_dim else [0.0]:
                latent = np.full(actor.latent_dim, z, dtype=np.float32)
                q = np.asarray(solve(actor, latent).values)
                v = np.where(
                    (edge[rows] == LINKED) & (actor.p != 1),
                    q[(rows + 1) % len(q)].max(1),
                    0.0,
                )
                residual = (v - q[rows, actions]) + (rewards - actor.p * v)
                errors.append(float(np.max(np.abs(residual))))
        result["constraint_error"] = max(errors, default=None)
    return result


if __name__ == "__main__":
    for path in sys.argv[1:]:
        file = actor_io.load(Path(path), jax.devices("cpu")[0])
        print(json.dumps(evaluate(file), allow_nan=False), flush=True)

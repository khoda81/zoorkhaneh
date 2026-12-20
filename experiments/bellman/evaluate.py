"""Score trusted live CartPole snapshots on common, independent resets."""

import json
import sys
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np
from zoorkhaneh import actor_io


def evaluate(file, episodes=100):
    policy = file.build()
    actor = file.snapshot.actor
    sample = jax.jit(policy.sample_batch)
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
    decoder = policy.decoder
    if hasattr(decoder, "terminal"):
        values = jax.jit(jax.vmap(policy.action_values, in_axes=(None, 0, None)))
        errors = []
        for z in [-1.0, 0.0, 1.0] if policy.latent_dim else [0.0]:
            latent = np.full(policy.latent_dim, z, dtype=np.float32)
            q = np.asarray(values(actor, decoder.states, latent))
            v = np.where(decoder.terminal | (policy.p == 1), 0.0, np.roll(q.max(1), -1))
            actual = q[np.arange(len(q)), decoder.actions]
            residual = (v - actual) + (1 - policy.p * v)
            errors.append(float(np.max(np.abs(residual))))
        result["anchor_error"] = max(errors)
    return result


if __name__ == "__main__":
    for path in sys.argv[1:]:
        file = actor_io.load(Path(path), jax.devices("cpu")[0])
        print(json.dumps(evaluate(file), allow_nan=False), flush=True)

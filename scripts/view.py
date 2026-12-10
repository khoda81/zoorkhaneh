"""Render a live, independent CPU actor from atomically replaced snapshots."""

import os
from pathlib import Path
from time import monotonic, sleep

import gymnasium as gym
import numpy as np
from pydantic.dataclasses import dataclass

from zoorkhaneh.config import CONFIG, Seed, parse_config


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class ViewConfig:
    actor_path: str
    sample: bool = False
    # For latent Q, sample one Gaussian latent at each episode reset.
    latent_per_episode: bool = False
    seed: Seed | None = None


def main() -> None:
    # Set the backend before importing JAX or any model modules.
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax

    from zoorkhaneh import actor_io

    from zoorkhaneh.collectors import gymnasium as collector
    from zoorkhaneh.rng import resolve_seed, spawn_seeds

    args = parse_config(ViewConfig)
    seed = resolve_seed(args.seed)
    print(f"seed={seed}", flush=True)
    env_seed, jax_seed = spawn_seeds(seed, 2)
    path = Path(args.actor_path)
    while not path.exists():
        sleep(0.25)

    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        stamp = path.stat().st_mtime_ns
        current = actor_io.load(path, cpu)
        model = current.model
        policy = model.build()
        env = gym.make(current.env, render_mode="human")
        actions = collector.ActionSpace(env.action_space)
        greedy = jax.jit(policy.greedy)
        sample = jax.jit(policy.sample)
        key = jax.random.key(jax_seed)
        try:
            obs, _ = env.reset(seed=env_seed)
            if args.latent_per_episode:
                key, episode_key = jax.random.split(key)
            score = 0.0
            next_poll = 0.0
            while True:
                now = monotonic()
                if now >= next_poll:
                    next_poll = now + 0.25
                    try:
                        changed = path.stat().st_mtime_ns
                        if changed != stamp:
                            new = actor_io.load(path, cpu)
                            if not new.model.compatible(model) or new.env != current.env:
                                raise ValueError("actor architecture or environment changed; restart viewer")
                            current = new
                            stamp = changed
                    except FileNotFoundError:
                        pass
                x = jax.device_put(np.asarray(obs, np.float32), cpu)
                if args.latent_per_episode:
                    # JAX keys are immutable; the same key and observation shape
                    # reproduce the same Gaussian draw throughout the episode.
                    action = sample(current.snapshot.actor, x, episode_key)
                elif args.sample:
                    key, sub = jax.random.split(key)
                    action = sample(current.snapshot.actor, x, sub)
                else:
                    action = greedy(current.snapshot.actor, x)
                obs, reward, terminated, truncated, _ = env.step(
                    actions.native(np.asarray(action))
                )
                score += float(reward)
                if not getattr(env.unwrapped, "isopen", True):
                    break
                if terminated or truncated:
                    print(f"actor={current.snapshot.version} return={score:.2f}", flush=True)
                    obs, _ = env.reset()
                    if args.latent_per_episode:
                        key, episode_key = jax.random.split(key)
                    score = 0.0
        except KeyboardInterrupt:
            pass
        finally:
            env.close()


if __name__ == "__main__":
    main()

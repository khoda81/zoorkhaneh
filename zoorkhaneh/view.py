"""Render a live, independent CPU actor from atomically replaced snapshots."""

import os

from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep

import gymnasium as gym
import numpy as np


@dataclass(frozen=True, kw_only=True)
class ViewConfig:
    actor_path: str
    sample: bool = False
    seed: int = 100000


def main() -> None:
    # Set the backend before importing JAX or any model modules.
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax

    from . import actor_io, collector, rmrl
    from .config import parse_config

    args = parse_config(ViewConfig)
    path = Path(args.actor_path)
    while not path.exists():
        sleep(0.25)

    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        stamp = path.stat().st_mtime_ns
        current = actor_io.load(path, cpu)
        model = current.model
        env = gym.make(current.env, render_mode="human")
        actions = collector.ActionSpace(env.action_space)
        greedy = jax.jit(lambda actor, s: rmrl.greedy(model, actor, s))
        sample = jax.jit(lambda actor, s, k: rmrl.sample_action(model, actor, s, k))
        key = jax.random.key(args.seed)
        try:
            obs, _ = env.reset(seed=args.seed)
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
                            if new.model != model or new.env != current.env:
                                raise ValueError("actor architecture or environment changed; restart viewer")
                            current = new
                            stamp = changed
                    except FileNotFoundError:
                        pass
                x = jax.device_put(np.asarray(obs, np.float32)[None], cpu)
                if args.sample:
                    key, sub = jax.random.split(key)
                    action = sample(current.snapshot.actor, x, sub)
                else:
                    action = greedy(current.snapshot.actor, x)
                obs, reward, terminated, truncated, _ = env.step(
                    actions.native(np.asarray(action)[0])
                )
                score += float(reward)
                if not getattr(env.unwrapped, "isopen", True):
                    break
                if terminated or truncated:
                    print(f"actor={current.snapshot.version} return={score:.2f}", flush=True)
                    obs, _ = env.reset()
                    score = 0.0
        except KeyboardInterrupt:
            pass
        finally:
            env.close()


if __name__ == "__main__":
    main()

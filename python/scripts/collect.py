"""Independent CPU Gymnasium collector for the native training server."""

import os
from contextlib import ExitStack
from time import monotonic
from urllib.request import urlopen

from pydantic import PositiveInt
from pydantic.dataclasses import dataclass

from zoorkhaneh.config import CONFIG, PositiveFinite, Seed, parse_config


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class CollectConfig:
    policy_url: str = "http://127.0.0.1:8080/policy"
    address: str = "127.0.0.1:8081"
    envs: PositiveInt = 1
    steps: PositiveInt | None = None
    refresh_seconds: PositiveFinite = 1.0
    seed: Seed | None = None


def download(url, cpu):
    from zoorkhaneh import actor_io

    # Only use a trusted trainer: model metadata selects executable Python.
    with urlopen(url, timeout=30) as response:
        data = response.read(128 * 1024 * 1024 + 1)
    if len(data) > 128 * 1024 * 1024:
        raise ValueError("policy snapshot exceeds 128 MiB")
    return actor_io.loads(data, cpu)


def collect(envs, streams, policy, get_actor, *, steps, seeds, key, progress=None):
    """Batch inference across environments; each owns its independent stream."""
    import jax
    import numpy as np
    from zoorkhaneh.experience import Message, Transition

    infer = jax.jit(policy.sample_batch)
    observations = []
    for env, stream, seed in zip(envs, streams, seeds, strict=True):
        obs, _ = env.reset(seed=seed)
        obs = np.array(obs, dtype=np.float32, copy=True)
        stream.send(Message(obs))
        observations.append(obs)

    collected = episodes = 0
    while steps is None or collected < steps:
        snapshot = get_actor()
        key, sub = jax.random.split(key)
        actions = np.asarray(infer(snapshot.actor, np.stack(observations), sub))
        for i, (env, stream) in enumerate(zip(envs, streams, strict=True)):
            if steps is not None and collected >= steps:
                break
            action = int(actions[i])
            obs, reward, terminated, truncated, _ = env.step(action)
            edge = Transition(action, float(reward), bool(terminated))
            if terminated:
                # The terminal observation is never needed. Reset directly.
                obs, _ = env.reset()
                stream.send(Message(obs, edge))
            elif truncated:
                # Preserve the true bootstrap successor before the reset.
                stream.send(Message(obs, edge))
                obs, _ = env.reset()
                stream.send(Message(obs))
            else:
                stream.send(Message(obs, edge))
            observations[i] = np.array(obs, dtype=np.float32, copy=True)
            collected += 1
            episodes += int(terminated or truncated)
        if progress is not None:
            progress(collected, episodes, snapshot.version)
    return collected, episodes


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    import gymnasium as gym
    import jax
    from tqdm.auto import tqdm
    from zoorkhaneh.collectors.stream import ExperienceStream
    from zoorkhaneh.model import ModelSpec
    from zoorkhaneh.rng import resolve_seed, spawn_seeds

    args = parse_config(CollectConfig)
    cpu = jax.devices("cpu")[0]
    seed = resolve_seed(args.seed)
    key_seed, *seeds = spawn_seeds(seed, args.envs + 1)
    host, port = args.address.rsplit(":", 1)
    address = (host.strip("[]"), int(port))
    current = download(args.policy_url, cpu)
    spec = current.model
    deadline = monotonic() + args.refresh_seconds

    def get_actor():
        nonlocal current, deadline
        if monotonic() >= deadline:
            new = download(args.policy_url, cpu)
            if new.env != current.env or not spec.compatible(new.model):
                raise ValueError("trainer changed environment or model; restart collector")
            current = new
            deadline = monotonic() + args.refresh_seconds
        return current.snapshot

    with jax.default_device(cpu), ExitStack() as stack:
        policy = spec.build()
        envs, streams = [], []
        for _ in range(args.envs):
            env = gym.make(current.env)
            stack.callback(env.close)
            if (not isinstance(env.observation_space, gym.spaces.Box)
                    or not isinstance(env.action_space, gym.spaces.Discrete)
                    or env.action_space.start != 0
                    or not spec.compatible(ModelSpec.from_space(
                        spec.module, env.observation_space, int(env.action_space.n)))):
                raise ValueError("collector environment does not match policy spaces")
            envs.append(env)
            streams.append(stack.enter_context(
                ExperienceStream(address, current.env, spec.obs_shape, spec.num_actions)))
        print(f"collecting {current.env} with {args.envs} streams; seed={seed}", flush=True)
        with tqdm(total=args.steps, desc="Collection", unit="step",
                  dynamic_ncols=True, mininterval=0.25) as bar:
            def progress(count, episodes, version):
                bar.set_postfix(
                    episodes=str(episodes),
                    policy=str(version),
                    refresh=False,
                )
                bar.update(count - bar.n)

            count, episodes = collect(envs, streams, policy, get_actor, steps=args.steps,
                                      seeds=seeds, key=jax.random.key(key_seed),
                                      progress=progress)
    print(f"sent {count} transitions, {episodes} completed episodes")


if __name__ == "__main__":
    main()

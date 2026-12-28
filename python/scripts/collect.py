"""Independent CPU Gymnasium collector for the native training server."""

import os
from contextlib import ExitStack
from time import monotonic
from typing import Annotated

from pydantic import Field, PositiveInt
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import CONFIG, Seed, parse_config
from zoorkhaneh.network import parse_address


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class CollectConfig:
    env: str | None = None
    policy_url: str = "http://127.0.0.1:10155/policy"
    # TODO: Should we have these two on two different ports? Why not merge them under a single listener and use paths?
    address: str = "127.0.0.1:64021"
    envs: PositiveInt = 1
    steps: PositiveInt | None = None
    # Keep one Gaussian latent per environment until termination or truncation.
    episode_latent: bool = False
    # Zero polls before each subsequent inference batch.
    refresh_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 1.0
    seed: Seed | None = None

    def __post_init__(self):
        parse_address(self.address)


def collect(envs, streams, get_actor, *, steps, seeds, key, episode_latent=False, progress=None, codec=None, prepare=lambda obs: obs):
    """Batch inference across environments; each owns its independent stream."""
    import jax
    import numpy as np
    from zoorkhaneh.experience import Message, Transition

    @jax.jit
    def infer(policy, obs, keys, previous, reset):
        # The collector only batches the state. Its structure belongs to the policy.
        latent = jax.vmap(policy.initial_latent)(keys)
        if previous is not None:
            def select(fresh, old):
                return jax.vmap(jax.lax.select)(reset, fresh, old)

            latent = jax.tree.map(select, latent, previous)
        values, successor = jax.vmap(policy.action_values)(obs, latent)
        return values.argmax(-1), latent if episode_latent else successor

    reset = np.ones(len(envs), dtype=bool)
    latent = None
    copy = codec.copy if codec is not None else lambda obs: jax.tree.map(lambda x: np.array(x, copy=True), obs)
    observations = []
    for env, stream, seed in zip(envs, streams, seeds, strict=True):
        obs, _ = env.reset(seed=seed)
        obs = copy(prepare(obs))
        stream.send(Message(obs))
        observations.append(obs)

    collected = episodes = 0
    while steps is None or collected < steps:
        snapshot = get_actor()
        key, sub = jax.random.split(key)
        batch = jax.tree.map(lambda *xs: np.stack(xs), *observations)
        actions, latent = infer(snapshot.actor, batch, jax.random.split(sub, len(envs)), latent, reset)
        actions = np.asarray(actions)
        for i, (env, stream) in enumerate(zip(envs, streams, strict=True)):
            if steps is not None and steps <= collected:
                break
            action = int(actions[i])
            obs, reward, terminated, truncated, _ = env.step(action)
            obs = prepare(obs)
            edge = Transition(action, float(reward), bool(terminated))
            reset[i] = terminated or truncated
            if terminated:
                # The terminal observation is never needed. Reset directly.
                obs, _ = env.reset()
                obs = prepare(obs)
                stream.send(Message(obs, edge))
            elif truncated:
                # Preserve the true bootstrap successor before the reset.
                stream.send(Message(obs, edge))
                obs, _ = env.reset()
                obs = prepare(obs)
                stream.send(Message(obs))
            else:
                stream.send(Message(obs, edge))
            observations[i] = copy(obs)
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
    from zoorkhaneh.actor_io import download
    from zoorkhaneh.collectors.stream import ExperienceStream
    from zoorkhaneh.model import actor_environment
    from zoorkhaneh.observation import ObservationCodec
    from zoorkhaneh.rng import resolve_seed, spawn_seeds

    args = parse_config(CollectConfig)
    cpu = jax.devices("cpu")[0]
    seed = resolve_seed(args.seed)
    key_seed, *seeds = spawn_seeds(seed, args.envs + 1)
    current = download(args.policy_url, cpu)
    spec = current.model
    env_id = actor_environment(current.env, args.env)
    codec = ObservationCodec(spec.storage_spec())
    deadline = None

    def get_actor():
        nonlocal current, deadline
        if deadline is None:
            deadline = monotonic() + args.refresh_seconds
        elif deadline <= monotonic():
            new = download(args.policy_url, cpu)
            current.validate_refresh(new, args.env)
            current = new
            deadline = monotonic() + args.refresh_seconds
        return current.snapshot

    with jax.default_device(cpu), ExitStack() as stack:
        envs, streams = [], []
        for _ in range(args.envs):
            env = gym.make(env_id)
            stack.callback(env.close)
            spec.validate_environment(env)
            envs.append(env)
            streams.append(stack.enter_context(
                ExperienceStream(args.address, codec, spec.num_actions)))
        print(f"collecting {env_id} with {args.envs} streams; seed={seed}", flush=True)
        with tqdm(total=args.steps, desc="Collection", unit="step",
                  dynamic_ncols=True, mininterval=0.25) as bar:
            def progress(count, episodes, version):
                bar.set_postfix(
                    episodes=str(episodes),
                    policy=str(version),
                    refresh=False,
                )
                bar.update(count - bar.n)

            count, episodes = collect(envs, streams, get_actor, steps=args.steps,
                                      seeds=seeds, key=jax.random.key(key_seed),
                                      episode_latent=args.episode_latent,
                                      progress=progress, codec=codec,
                                      prepare=spec.prepare_observation)
    print(f"sent {count} transitions, {episodes} completed episodes")


if __name__ == "__main__":
    main()

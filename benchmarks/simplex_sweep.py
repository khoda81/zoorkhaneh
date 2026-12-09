"""Online paired discrete benchmarks using the production training CLI."""

import argparse
import json
import os
import secrets
import subprocess
import sys
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any, TypedDict

import gymnasium as gym
import numpy as np

NATIVE = ("CartPole-v1", "MountainCar-v0", "Acrobot-v1", "LunarLander-v3")
SEEDS = (0, 1, 2)
POLICIES = ("simplex", "simplex-transfer")
NAMESPACE = "rose"
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32) / 255


def flatten(env_id: str, **kwargs: Any) -> gym.Env:
    return gym.wrappers.FlattenObservation(gym.make(env_id, **kwargs))


def taxi(**kwargs: Any) -> gym.Env:
    from gymnasium.envs.toy_text.taxi import TaxiEnv

    env = gym.make("Taxi-v4", **kwargs)
    factors = gym.spaces.MultiDiscrete([5, 5, 5, 4])
    taxi_env = env.unwrapped
    assert isinstance(taxi_env, TaxiEnv)

    def encode(state: int) -> np.ndarray:
        indices = np.fromiter(taxi_env.decode(state), dtype=np.int64, count=4)
        return np.asarray(gym.spaces.flatten(factors, indices))

    return gym.wrappers.TransformObservation(
        env, encode, gym.spaces.flatten_space(factors)
    )


def car_racing() -> gym.Env:
    env = gym.make("CarRacing-v3", continuous=False)

    def grayscale(obs: np.ndarray) -> np.ndarray:
        blocks = obs.reshape(16, 6, 16, 6, 3).mean(axis=(1, 3), dtype=np.float32)
        return (blocks @ LUMA).ravel()

    space = gym.spaces.Box(0, 1, shape=(256,), dtype=np.float32)
    return gym.wrappers.TransformObservation(env, grayscale, space)


def binned(env_id: str, bins: int) -> gym.Env:
    return gym.wrappers.DiscretizeAction(gym.make(env_id), bins, multidiscrete=False)


def joint_commands(env_id: str) -> gym.Env:
    env = gym.make(env_id)
    space = env.action_space
    assert isinstance(space, gym.spaces.Box)
    dofs = space.shape[0]
    coordinated = np.random.default_rng(0).uniform(-1, 1, (31 - dofs, dofs))
    directions = np.concatenate((np.eye(dofs), coordinated))
    # 63 commands: neutral, mirrored single-axis controls, and mirrored joint controls.
    normalized = np.concatenate((np.zeros((1, dofs)), directions, -directions))
    midpoint = (space.low + space.high) / 2
    commands = (midpoint + normalized * (space.high - midpoint)).astype(space.dtype)
    return gym.wrappers.TransformAction(
        env, commands.__getitem__, gym.spaces.Discrete(len(commands))
    )


ADAPTED: dict[str, Callable[..., gym.Env]] = {
    "Blackjack-v1": partial(flatten, "Blackjack-v1"),
    "FrozenLake-v1": partial(flatten, "FrozenLake-v1", is_slippery=True),
    "FrozenLakeDeterministic-v1": partial(flatten, "FrozenLake-v1", is_slippery=False),
    "FrozenLake8x8-v1": partial(flatten, "FrozenLake8x8-v1", is_slippery=True),
    "FrozenLake8x8Deterministic-v1": partial(
        flatten, "FrozenLake8x8-v1", is_slippery=False
    ),
    "CliffWalking-v1": partial(flatten, "CliffWalking-v1", max_episode_steps=200),
    "CliffWalkingSlippery-v1": partial(
        flatten, "CliffWalkingSlippery-v1", max_episode_steps=200
    ),
    "Taxi-v4": taxi,
    "TaxiRainy-v4": partial(taxi, is_rainy=True),
    "TaxiFicklePassenger-v4": partial(taxi, fickle_passenger=True),
    "LunarLanderWind-v3": partial(gym.make, "LunarLander-v3", enable_wind=True),
    "CarRacingDiscrete-v3": car_racing,
    "PendulumDiscrete-v1": partial(binned, "Pendulum-v1", 5),
    "MountainCarContinuousDiscrete-v0": partial(binned, "MountainCarContinuous-v0", 5),
    "LunarLanderContinuousDiscrete-v3": partial(binned, "LunarLanderContinuous-v3", 3),
    "BipedalWalkerDiscrete-v3": partial(binned, "BipedalWalker-v3", 3),
    "BipedalWalkerHardcoreDiscrete-v3": partial(binned, "BipedalWalkerHardcore-v3", 3),
    "InvertedPendulumDiscrete-v5": partial(binned, "InvertedPendulum-v5", 5),
    "InvertedDoublePendulumDiscrete-v5": partial(
        binned, "InvertedDoublePendulum-v5", 5
    ),
    "ReacherDiscrete-v5": partial(binned, "Reacher-v5", 3),
    "SwimmerDiscrete-v5": partial(binned, "Swimmer-v5", 3),
    "HopperDiscrete-v5": partial(binned, "Hopper-v5", 3),
    "Walker2dDiscrete-v5": partial(joint_commands, "Walker2d-v5"),
    "HalfCheetahDiscrete-v5": partial(joint_commands, "HalfCheetah-v5"),
    "PusherDiscrete-v5": partial(joint_commands, "Pusher-v5"),
    "AntDiscrete-v5": partial(joint_commands, "Ant-v5"),
    "HumanoidDiscrete-v5": partial(joint_commands, "Humanoid-v5"),
    "HumanoidStandupDiscrete-v5": partial(joint_commands, "HumanoidStandup-v5"),
}


def register_environments() -> None:
    for task, factory in ADAPTED.items():
        gym.register(
            id=f"{NAMESPACE}/{task}",
            entry_point=factory,
            order_enforce=False,
            disable_env_checker=True,
        )


class Job(TypedDict):
    name: str
    seed: int
    task: str
    policy: str
    wandb_id: str
    command: list[str]


def jobs(steps: int) -> Iterator[Job]:
    for seed in SEEDS:
        for task in (*NATIVE, *ADAPTED):
            native = task in NATIVE
            env_id = task if native else f"benchmarks.simplex_sweep:{NAMESPACE}/{task}"
            policies = (*POLICIES, "softmax") if native else POLICIES
            for policy in policies:
                name = f"rose-{task}-{policy}-s{seed}"
                command = [
                    sys.executable,
                    "-m",
                    "zoorkhaneh.train",
                    "--env",
                    env_id,
                    "--seed",
                    str(seed),
                    "--steps",
                    str(steps),
                    "--policy",
                    policy,
                    "--mode",
                    "single-exact",
                    "--critic",
                    "direct",
                    "--architecture",
                    "silu",
                    "--hidden",
                    "64",
                    "64",
                    "--batch-size",
                    "256",
                    "--update-chunk",
                    "64",
                    "--wandb",
                    "--wandb-name",
                    name,
                ]
                yield {
                    "name": name,
                    "seed": seed,
                    "task": task,
                    "policy": policy,
                    "wandb_id": secrets.token_hex(4),
                    "command": command,
                }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan = list(jobs(args.steps))
    with (output / "jobs.json").open("x") as file:
        json.dump(plan, file, indent=2)
        file.write("\n")

    env = os.environ | {
        "WANDB_MODE": "online",
        "WANDB_ENTITY": "axiom",
        "WANDB_RUN_GROUP": output.name,
        "WANDB_RESUME": "never",
        "WANDB_DIR": str(output),
        "WANDB_DISABLE_GIT": "true",
    }
    failures = 0
    with (output / "events.jsonl").open("x", buffering=1) as journal:
        for index, job in enumerate(plan, start=1):
            name, run_id = job["name"], job["wandb_id"]
            print(f"[{index}/{len(plan)}] {name}", flush=True)
            print(
                json.dumps({"name": name, "wandb_id": run_id, "event": "start"}),
                file=journal,
            )
            result = subprocess.run(
                job["command"], env=env | {"WANDB_RUN_ID": run_id}, check=False
            )
            print(
                json.dumps(
                    {"name": name, "wandb_id": run_id, "returncode": result.returncode}
                ),
                file=journal,
            )
            failures += result.returncode != 0

    print(f"{len(plan) - failures}/{len(plan)} runs completed", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
else:
    register_environments()

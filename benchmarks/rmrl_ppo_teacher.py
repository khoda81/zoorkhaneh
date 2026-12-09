"""Local SB3 PPO control and replay for the MuJoCo locomotion panel."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from tqdm.auto import tqdm


def rollouts(env, policy, seed, episodes, noise, rows):
    rng = np.random.default_rng(seed)
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total = 0.0
        while True:
            action, _ = policy.predict(obs, deterministic=True)
            action = np.clip(action + rng.normal(0, noise, action.shape), -1, 1).astype(
                np.float32
            )
            successor, reward, terminated, truncated, _ = env.step(action)
            if rows is not None:
                rows.append((obs, action, reward, not terminated, successor))
            obs = successor
            total += float(reward)
            if terminated or truncated:
                returns.append(total)
                break
    return returns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True, choices=("HalfCheetah-v5", "Hopper-v5"))
    parser.add_argument("--steps", type=int, default=204800)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    vector = make_vec_env(args.env, n_envs=8, seed=args.seed)
    policy = PPO(
        "MlpPolicy",
        vector,
        seed=args.seed,
        device="cpu",
        n_steps=256,
        batch_size=256,
        n_epochs=10,
    )
    with (
        gym.make(args.env) as env,
        tqdm(total=args.steps, desc=args.env, unit="step") as bar,
    ):

        class Track(BaseCallback):
            best = -np.inf

            def _on_step(self) -> bool:
                bar.update(self.num_timesteps - bar.n)
                if self.num_timesteps % 20480 == 0:
                    scores = rollouts(env, self.model, 90000, 5, 0, None)
                    mean = float(np.mean(scores))
                    tqdm.write(
                        json.dumps(
                            {"steps": self.num_timesteps, "validation_returns": scores}
                        )
                    )
                    if self.best < mean:
                        self.best = mean
                        self.model.save(args.output / "teacher")
                return True

        policy.learn(args.steps, callback=Track())
        policy = PPO.load(args.output / "teacher", device="cpu")
        heldout = rollouts(env, policy, 100000, 10, 0, None)
        rows = []
        clean = rollouts(env, policy, 1000, args.episodes // 2, 0, rows)
        noisy = rollouts(env, policy, 2000, args.episodes // 2, 0.2, rows)
        s, a, r, mask, sn = zip(*rows)
        np.savez_compressed(
            args.output / "replay.npz",
            version=np.int32(1),
            env_id=args.env,
            obs=np.asarray(s, np.float32),
            act=np.asarray(a, np.float32),
            reward=np.asarray(r, np.float32),
            bootstrap=np.asarray(mask, bool),
            next_obs=np.asarray(sn, np.float32),
        )
        results = {
            "heldout_returns": heldout,
            "clean_replay_returns": clean,
            "noisy_replay_returns": noisy,
            "transitions": len(rows),
            "terminals": int(np.count_nonzero(~np.asarray(mask))),
        }
        (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    vector.close()


if __name__ == "__main__":
    main()

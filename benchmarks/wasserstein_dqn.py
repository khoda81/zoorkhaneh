"""Fixed-replay experiment on a discrete-action Gymnasium environment."""

import argparse
import random

import gymnasium as gym
import numpy as np
import torch

from general_q.agents.td3 import TransitionBatch
from general_q.agents.wasserstein_dqn import WassersteinDQN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--data", type=int, default=20000)
    parser.add_argument("--updates", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="sgd")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.data, args.updates, args.batch_size) <= 0:
        parser.error("data, updates and batch size must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = gym.make(args.env)
    if not isinstance(env.action_space, gym.spaces.Discrete) or not isinstance(
        env.observation_space, gym.spaces.Box
    ):
        raise ValueError("requires Discrete actions and Box observations")
    count = env.action_space.n
    actions = torch.eye(count, device=args.device)
    obs, _ = env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    agent = WassersteinDQN(
        np.size(obs), count, lr=args.lr, gamma=args.gamma, device=args.device,
        optimizer_cls={"sgd": torch.optim.SGD, "adam": torch.optim.Adam}[args.optimizer],
    )

    # Freeze data collection before any optimization. Off-policy random data
    # can be replaced by expert data without knowing behavior probabilities.
    observations, chosen, rewards, terminals, successors = [], [], [], [], []
    for _ in range(args.data):
        action = env.action_space.sample()
        successor, reward, terminated, truncated, _ = env.step(action)
        observations.append(np.asarray(obs).flatten().copy())
        chosen.append(int(action) - env.action_space.start)
        rewards.append(reward)
        terminals.append(terminated)
        successors.append(np.asarray(successor).flatten().copy())
        obs = env.reset()[0] if terminated or truncated else successor
    def tensor(values, dtype=torch.float32):
        return torch.as_tensor(np.asarray(values), dtype=dtype, device=args.device)
    data = TransitionBatch(
        tensor(observations), actions[tensor(chosen, torch.long)],
        tensor(rewards), tensor(terminals, torch.bool), tensor(successors),
    )

    @torch.no_grad()
    def evaluate():
        returns = []
        for i in range(5):
            obs, _ = env.reset(seed=args.seed + 10000 + i)
            total = 0.
            while True:
                index = agent.act(tensor(obs).reshape(1, -1), actions).item()
                obs, reward, terminated, truncated, _ = env.step(
                    index + env.action_space.start
                )
                total += reward
                if terminated or truncated:
                    break
            returns.append(total)
        return np.mean(returns)

    print(f"initial return={evaluate():.2f}")
    for step in range(1, args.updates + 1):
        idx = torch.randint(args.data, (args.batch_size,), device=args.device)
        batch = TransitionBatch(*(field[idx] for field in data))
        metrics = agent.update(batch, actions)
        if step == 1 or step % 500 == 0 or step == args.updates:
            print(
                f"step={step} "
                + " ".join(f"{k}={v.item():.6g}" for k, v in metrics.items())
                + f" return={evaluate():.2f}"
            )
    env.close()


if __name__ == "__main__":
    main()

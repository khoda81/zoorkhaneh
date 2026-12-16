"""A fully observed, finite-horizon DoorKey experiment (not a library change)."""

import gymnasium as gym
import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX, STATE_TO_IDX
from minigrid.wrappers import FullyObsWrapper


class DoorKeyObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        shape = env.observation_space["image"].shape
        # The full-grid wrapper uses the third channel for agent direction too.
        maxima = np.array([max(OBJECT_TO_IDX.values()), max(COLOR_TO_IDX.values()),
                           max(3, max(STATE_TO_IDX.values()))], dtype=np.uint8)
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(np.zeros(shape, np.uint8),
                                    np.broadcast_to(maxima, shape).copy(), dtype=np.uint8),
            "direction": gym.spaces.Discrete(4),
            "carrying": gym.spaces.Discrete(2),
            "time": gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32),
        })

    def observation(self, obs):
        base = self.unwrapped
        # DoorKey has a fixed mission and only one type of carryable item: the key.
        return {
            "image": obs["image"],
            "direction": obs["direction"],
            "carrying": int(base.carrying is not None),
            "time": np.array([min(1.0, base.step_count / base.max_steps)], np.float32),
        }

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        # The deadline is part of this finite-horizon task, not an external
        # rollout cutoff. At the deadline the learner must not bootstrap.
        if self.unwrapped.step_count >= self.unwrapped.max_steps:
            terminated, truncated = True, False

        reward *= 100.0
        obs = self.observation(obs)
        return obs, reward, terminated, truncated, info


def make_env(**kwargs):
    env = gym.make("minigrid:MiniGrid-DoorKey-8x8-v0", **kwargs)
    env = FullyObsWrapper(env)
    return DoorKeyObservation(env)


gym.register(id="Zoorkhaneh-DoorKey-8x8-v0", entry_point=make_env)

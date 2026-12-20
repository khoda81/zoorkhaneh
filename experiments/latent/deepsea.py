"""Gymnasium version of deterministic bsuite DeepSea, fixed 10x10 layout.

Rules: https://github.com/google-deepmind/bsuite/blob/main/bsuite/environments/deep_sea.py
"""

import os
from typing import ClassVar

import gymnasium as gym
import numpy as np

SIZE = 10
RIGHT = np.random.RandomState(42).binomial(1, 0.5, (SIZE, SIZE))


class DeepSea(gym.Env):
    metadata: ClassVar = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.observation_space = gym.spaces.Box(0, 1, (SIZE, SIZE), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.report = os.getenv("PILOT_REPORT_GOALS") == "1"
        self.episodes = 0

    def _obs(self):
        obs = np.zeros((SIZE, SIZE), np.float32)
        if self.row < SIZE:
            obs[self.row, self.col] = 1.0
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.row = self.col = 0
        self.episodes += 1
        return self._obs(), {}

    def step(self, action):
        right = action == RIGHT[self.row, self.col]
        goal = right and self.col == SIZE - 1
        if goal and self.report:
            print(f"sea-goal={self.episodes}", flush=True)
        self.row += 1
        self.col = min(self.col + 1, SIZE - 1) if right else max(0, self.col - 1)
        reward = float(goal) - (0.01 / SIZE if right else 0.0)
        return self._obs(), reward, self.row == SIZE, False, {}

    def render(self):
        grid = np.empty((SIZE, SIZE, 3), np.uint8)
        grid[:] = (17, 47, 82)
        grid[np.triu_indices(SIZE, 1)] = (9, 21, 39)
        grid[-1, -1] = (255, 195, 55)
        if self.row < SIZE:
            grid[self.row, self.col] = (82, 230, 207)
        frame = grid.repeat(36, axis=0).repeat(36, axis=1)
        frame[::36, :, :] = frame[:, ::36, :] = (5, 10, 24)
        return frame


gym.register("ProbeDeepSea-v0", entry_point=DeepSea)

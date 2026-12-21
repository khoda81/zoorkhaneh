"""Opt-in observation adapters for production training and live rendering."""

from typing import Any

import gymnasium as gym
import numpy as np


# TODO: This should probably be moved to examples or experiments
def car_racing(**kwargs: Any) -> gym.Env:
    """Discrete CarRacing with 32x32 grayscale observations, flattened for replay."""
    env = gym.make("CarRacing-v3", continuous=False, max_episode_steps=2000, **kwargs)
    luma = np.array([0.299, 0.587, 0.114], dtype=np.float32) / 255

    def grayscale(obs: np.ndarray) -> np.ndarray:
        blocks = obs.reshape(32, 3, 32, 3, 3).mean(axis=(1, 3), dtype=np.float32)
        return (blocks @ luma).ravel()

    space = gym.spaces.Box(0, 1, shape=(32 * 32,), dtype=np.float32)
    return gym.wrappers.TransformObservation(env, grayscale, space)


gym.register(id="CarRacingCNN-v3", entry_point=car_racing)

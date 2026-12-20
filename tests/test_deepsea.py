"""Check the pilot's exact reward path and common dynamics across streams."""

from itertools import product
from pathlib import Path

import gymnasium as gym
import numpy as np


def test_deepsea_goal_and_rewards(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.latent.deepsea import RIGHT, SIZE

    env = gym.make("ProbeDeepSea-v0", render_mode="rgb_array")
    try:
        winning = []
        for seed, actions in enumerate(product((0, 1), repeat=SIZE)):
            obs, _ = env.reset(seed=seed)
            assert obs[0, 0] == 1
            total = 0.0
            for t, action in enumerate(actions, 1):
                obs, reward, terminal, timeout, _ = env.step(action)
                assert terminal == (t == SIZE) and not timeout
                assert obs.sum() == int(not terminal)
                total += reward
            if 0 < total:
                winning.append(actions)
                np.testing.assert_allclose(total, 0.99)
        assert winning == [tuple(RIGHT.diagonal())]
        assert env.render().shape == (360, 360, 3)
    finally:
        env.close()

import numpy as np

from scripts.benchmarks.reward_precision import reconstruct


def test_reconstruction_rebases_only_at_discontinuities():
    reward = np.array([2**24, 1, 2, 1], np.float32)
    old, _ = reconstruct(reward, np.array([True, False, False, False]))
    new, _ = reconstruct(reward, np.array([False, True, False, False]))
    np.testing.assert_array_equal(old, reward)
    np.testing.assert_array_equal(new, [2**24, 0, 2, 1])

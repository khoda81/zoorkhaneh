import numpy as np
import pytest
import torch
from gymnasium import spaces

from general_q.agents.replay_index import ReplayIndex
from general_q.agents.replay_memory import InvalidMemoryState, ReplayMemory


def test_index_random_wraparound():
    rng = np.random.default_rng(42)
    index = ReplayIndex(32, lanes=4, seed=7)
    histories = [[] for _ in range(4)]
    for _ in range(2000):
        lanes = np.flatnonzero(rng.random(4) < 0.8)
        resets = lanes[~index.open[lanes] | (rng.random(len(lanes)) < 0.1)]
        transitions = np.setdiff1d(lanes, resets)
        for group, initial in ((resets, True), (transitions, False)):
            closed = rng.random(len(group)) < 0.2
            slots = index.append(group, initial=initial, closed=closed)
            for lane, slot in zip(group, slots):
                histories[lane].append(((slot, lane), initial))
                histories[lane] = histories[lane][-8:]
            expected = {
                source
                for history in histories
                for (source, _), (_, initial) in zip(history, history[1:])
                if not initial
            }
            assert set(zip(*np.nonzero(index.linked))) == expected
            assert len(index) == len(expected)
            coords = np.unravel_index(index.dense[:len(index)], index.shape)
            assert set(zip(*coords)) == expected
            np.testing.assert_array_equal(
                index.sparse[coords], np.arange(len(index))
            )
            source, destination, lane = index.sample(100)
            assert set(zip(source, lane)) == expected
            assert len(source) == len(expected)
            np.testing.assert_array_equal(destination, (source + 1) % index.rows)
    index.clear()
    assert len(index) == 0
    assert index.sample(5).shape == (3, 0)
    assert not index.linked.any()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
))])
def test_payload_and_episode_boundaries(device):
    obs = spaces.Box(-100, 100, shape=(1,), dtype=np.float32)
    replay = ReplayMemory(obs, obs, 8, lanes=2, seed=1, device=device)
    replay.append_initial([[0], [10]])
    replay.append_transition([[1], [2]], [3, 4], [False, True], [True, False], [[1], [11]])
    replay.append_initial([[20], [30]])
    replay.append_transition([[5], [6]], [7, 8], [False, False], [False, False], [[21], [31]])
    replay.append_transition([[9], [10]], [11, 12], [False, False], [False, False], [[22], [32]])
    sample = replay.sample(100).map
    sources = sample["observation"].data.cpu().numpy().ravel()
    destinations = sample["new_observation"].data.cpu().numpy().ravel()
    # Ring has overwritten the first initial record of both lanes.
    assert sorted(zip(sources, destinations)) == [(20, 21), (21, 22), (30, 31), (31, 32)]
    assert not sample["is_terminal"].data.any()
    replay.clear()
    assert len(replay) == 0
    with pytest.raises(InvalidMemoryState):
        replay.append_transition([[0], [0]], [0, 0], False, False, [[0], [0]])


def test_terminal_and_truncated_are_distinct():
    obs = spaces.Box(-100, 100, shape=(1,), dtype=np.float32)
    replay = ReplayMemory(obs, spaces.Discrete(3), 8, device="cpu", seed=1)
    replay.append_initial([0])
    replay.append_transition(1, 2, False, True, [1])
    with pytest.raises(InvalidMemoryState):
        replay.append_transition(1, 2, False, False, [2])
    replay.append_initial([10])
    replay.append_transition(2, 3, True, False, [11])
    sample = replay.sample(2).map
    assert sample["is_terminal"].data.sum().item() == 1
    assert "truncated" not in sample
    assert sorted(zip(sample["observation"].data.ravel().tolist(), sample["new_observation"].data.ravel().tolist())) == [(0, 1), (10, 11)]
    assert len(replay) == 2
    assert len(replay.sample(10, replace=True).map["reward"].data) == 10


def test_strict_reset():
    obs = spaces.Box(-100, 100, shape=(1,), dtype=np.float32)
    replay = ReplayMemory(obs, obs, 4, device="cpu", auto_truncate=False)
    replay.append_initial([0])
    with pytest.raises(InvalidMemoryState):
        replay.append_initial([1])
    replay.append_transition([1], 0, False, True, [1])
    replay.append_initial([2])
    assert len(replay) == 1


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
))])
def test_vector_step_and_partial_resets(device):
    obs = spaces.Box(-100, 100, shape=(1,), dtype=np.float32)
    replay = ReplayMemory(obs, obs, 12, lanes=3, seed=2, device=device)
    assert replay.index.shape == (4, 3)
    assert replay.backend.storage.map["new_observation"].data.shape == (4, 3, 1)
    replay.append_initial([[0], [10], [20]])
    replay.append_step(
        [[1], [2], [3]], [1, 2, 3], [False, True, False],
        [True, False, False], [[1], [11], [21]],
        reset_observations=[[30], [40]],
    )
    replay.append_step(
        [[4], [5], [6]], [4, 5, 6], False, False, [[31], [41], [22]],
    )
    np.testing.assert_array_equal(replay.index.tail, [3, 3, 2])
    sample = replay.sample(100).map
    sources = sample["observation"].data.cpu().numpy().ravel()
    destinations = sample["new_observation"].data.cpu().numpy().ravel()
    terminal = sample["is_terminal"].data.cpu().numpy().ravel()
    assert sorted(zip(sources, destinations, terminal)) == [
        (0, 1, False), (10, 11, True), (20, 21, False),
        (21, 22, False), (30, 31, False), (40, 41, False),
    ]
    assert len(replay) == 6

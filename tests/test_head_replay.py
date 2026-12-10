import jax
import numpy as np
import pytest

from zoorkhaneh import replay_io
from zoorkhaneh.engine import replay
from zoorkhaneh.engine.replay_runtime import HeadReplay
from zoorkhaneh.experience import Message, Transition


def start(obs):
    return Message(np.array([obs], np.float32))


def step(obs, action=1, reward=1, terminal=False):
    return Message(np.array([obs], np.float32), Transition(action, reward, terminal))


def make(capacity, seed=42, mutable=False):
    with jax.default_device(jax.devices("cpu")[0]):
        return HeadReplay(replay.flat_init(capacity, (1,), (), np.int32),
                          seed=seed, mutable=mutable)


def rows(runtime):
    snapshot = runtime.snapshot()
    b = replay_io.export(snapshot)
    assert runtime.size == len(b.reward)
    assert runtime.size == np.count_nonzero(np.asarray(snapshot.edge) & replay.LINK_BIT)
    return sorted(zip(b.obs[:, 0], b.act, b.reward, b.bootstrap, b.next_obs[:, 0]))


class Positions:
    """Force otherwise random allocation locations for collision tests."""
    def __init__(self, *positions):
        self.positions = iter(positions)

    def integers(self, capacity):
        position = next(self.positions)
        assert 0 <= position < capacity
        return position


@pytest.mark.parametrize("mutable", [False, True])
def test_random_allocation_collision_and_relocation(mutable):
    r = make(8, mutable=mutable)
    r._rng = Positions(0, 2, 5)
    a, b = r.open_stream(), r.open_stream()
    r.append([(a, start(10)), (b, start(20)),
              (a, step(11, reward=2)), (a, step(12, reward=3)),
              (b, step(21, reward=7))])
    # A overwrote B's head. B's previous observation was kept on the host.
    assert rows(r) == [(10, 1, 2, True, 11), (11, 1, 3, True, 12),
                       (20, 1, 7, True, 21)]
    assert r._heads[a].position == 2 and r._heads[b].position == 6
    r.close_stream(a)
    r.close_stream(b)
    assert r.size == 3 and not r._heads and not r._owners


@pytest.mark.parametrize("mutable", [False, True])
def test_terminal_incoming_edge_is_invalidated_by_overwrite(mutable):
    r = make(6, mutable=mutable)
    r._rng = Positions(0, 1, 3)
    a, b = r.open_stream(), r.open_stream()
    r.append([(a, start(10)), (a, step(20, reward=3, terminal=True))])
    assert rows(r) == [(10, 1, 3, False, 0)]
    r.append([(b, start(99))])
    assert rows(r) == []
    r.append([(a, step(21, reward=5))])
    assert rows(r) == [(20, 1, 5, True, 21)]


def test_wraparound_terminal_truncation_and_unlink():
    r = make(8)
    r._rng = Positions(6)
    a = r.open_stream()
    r.append([(a, start(0)), (a, step(1, reward=2)),
              (a, step(10, reward=3, terminal=True)),
              (a, step(11, reward=4)), (a, start(20)),
              (a, step(21, reward=-1))])
    assert rows(r) == [(0, 1, 2, True, 1), (1, 1, 3, False, 0),
                       (10, 1, 4, True, 11), (20, 1, -1, True, 21)]
    s = r.snapshot()
    np.testing.assert_array_equal(np.asarray(s.storage.reward)[[6, 7, 0, 1, 2, 3]],
                                  [0, 2, 5, 9, 0, -1])
    _, batch = r.sample(jax.random.key(42), 256, 12)
    known = set(rows(r))
    valid = np.asarray(batch.valid)
    bootstrap = np.asarray(batch.bootstrap)
    for obs, act, rew, boot, next_obs in zip(
        np.asarray(batch.obs)[:, :-1, 0][valid], np.asarray(batch.act)[valid],
        np.asarray(batch.reward)[valid], bootstrap[valid],
        np.where(bootstrap, np.asarray(batch.obs)[:, 1:, 0], 0)[valid],
    ):
        assert (obs, act, rew, boot, next_obs) in known


@pytest.mark.parametrize("capacity", [2, 7, 31])
@pytest.mark.parametrize("mutable", [False, True])
def test_coalesced_matches_sequential_and_never_invents_edges(capacity, mutable):
    bulk, serial = make(capacity, mutable=mutable), make(capacity)
    streams = [bulk.open_stream() for _ in range(5)]
    assert streams == [serial.open_stream() for _ in range(5)]
    rng = np.random.default_rng(42)
    previous = {}
    evidence = set()
    for tick in range(12):
        messages = []
        for j in range(17):
            s = int(rng.integers(5))
            obs = tick * 17 + j + 1
            if s not in previous or rng.random() < .25:
                msg = start(obs)
            else:
                terminal = bool(rng.random() < .3)
                reward = int(rng.integers(-10, 11))
                msg = step(obs, s, reward, terminal)
                evidence.add((previous[s], s, reward, not terminal, 0 if terminal else obs))
            previous[s] = obs
            messages.append((s, msg))
            serial.append([(s, msg)])
        bulk.append(messages)
        assert set(rows(bulk)) <= evidence
        assert rows(bulk) == rows(serial)
        assert bulk._owners == serial._owners
        for a, b in zip(jax.tree.leaves(bulk.snapshot()), jax.tree.leaves(serial.snapshot())):
            np.testing.assert_array_equal(a, b)
        topology = np.asarray(bulk.snapshot().edge)
        for pos, stream in bulk._owners.items():
            assert bulk._heads[stream].position == pos
            assert topology[pos] == replay.EMPTY


def test_rejected_batch_is_atomic_and_disconnected_stream_is_not_reused():
    r = make(16)
    r._rng = Positions(0, 5, 10)
    a = r.open_stream()
    with pytest.raises(ValueError, match="first message"):
        r.append([(a, step(1))])
    with pytest.raises(ValueError, match="invalid observation"):
        r.append([(a, start(0)), (a, Message(np.zeros(2), Transition(0, 1, False)))])
    assert r._heads[a].observation is None and r.size == 0
    r.append([(a, start(0)), (a, step(1))])
    snapshot = r.snapshot()
    r.close_stream(a)
    b = r.open_stream()
    assert a != b
    with pytest.raises(ValueError, match="first message"):
        r.append([(b, step(2))])
    assert rows(r) == [(0, 1, 1, True, 1)]
    r.append([(b, start(100)), (b, step(101))])
    r.restore(snapshot)
    assert rows(r) == [(0, 1, 1, True, 1)]
    assert r._heads[b].position is None
    r.append([(b, step(102))])
    assert (101, 1, 1, True, 102) in rows(r)

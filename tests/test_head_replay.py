import jax
import numpy as np
import pytest
from zoorkhaneh.engine import replay
from zoorkhaneh.engine.replay_runtime import HeadReplay
from zoorkhaneh.experience import Message, Transition


def start(obs):
    return Message(np.array([obs], np.float32))


def step(obs, action=1, reward=1, terminal=False):
    return Message(np.array([obs], np.float32), Transition(np.int32(action), float(reward), terminal))


def make(capacity, seed=42, mutable=False):
    with jax.default_device(jax.devices("cpu")[0]):
        return HeadReplay(replay.flat_init(capacity, (1,), (), np.int32),
                          seed=seed, mutable=mutable)


def rows(runtime):
    snapshot = runtime.snapshot()
    edge = np.asarray(snapshot.edge)
    src = np.flatnonzero(edge & replay.LINK_BIT)
    dst = (src + 1) % len(edge)
    obs, act, reward = map(np.asarray, snapshot.storage)
    boot = (edge[src] & replay.BOOTSTRAP_BIT) != 0
    assert runtime.size == len(src)
    return sorted(zip(obs[src, 0], act[src], reward[src],
                      boot, np.where(boot, obs[dst, 0], 0)))


class Positions:
    """Force ranks among non-head cells for collision tests."""
    def __init__(self, *positions):
        self.positions = iter(positions)

    def integers(self, capacity):
        position = next(self.positions)
        assert 0 <= position < capacity
        return position


@pytest.mark.parametrize("mutable", [False, True])
def test_random_allocation_collision_and_relocation(mutable):
    r = make(8, mutable=mutable)
    r._writer._rng = Positions(0, 1, 3)
    a, b = 1, 2
    r.append([(a, start(10)), (b, start(20)),
              (a, step(11, reward=2)), (a, step(12, reward=3))])
    assert r._writer._heads[b].position == 5
    assert r._writer._heads[b].observation.item() == 20
    assert r._writer._owners == {2: a, 5: b}
    r.append([(b, step(21, reward=7))])
    # A overwrote B's head. B was relocated immediately.
    assert rows(r) == [(10, 1, 2, True, 11), (11, 1, 3, True, 12),
                       (20, 1, 7, True, 21)]
    assert r._writer._heads[a].position == 2 and r._writer._heads[b].position == 6
    r.append([(a, None), (b, None)])
    assert r.size == 3 and not r._writer._heads and not r._writer._owners


@pytest.mark.parametrize("mutable", [False, True])
def test_terminal_incoming_edge_is_invalidated_by_overwrite(mutable):
    r = make(6, mutable=mutable)
    r._writer._rng = Positions(0, 1)
    a, b = 1, 2
    r.append([(a, start(10)), (a, step(20, reward=3, terminal=True)), (a, None)])
    assert rows(r) == [(10, 1, 3, False, 0)]
    r.append([(b, start(99))])
    assert rows(r) == []


def test_wraparound_terminal_truncation_and_unlink():
    r = make(8)
    r._writer._rng = Positions(6)
    a = 1
    r.append([(a, start(0)), (a, step(1, reward=2)),
              (a, step(10, reward=3, terminal=True)),
              (a, step(11, reward=4)), (a, start(20)),
              (a, step(21, reward=-1))])
    assert rows(r) == [(0, 1, 2, True, 1), (1, 1, 3, False, 0),
                       (10, 1, 4, True, 11), (20, 1, -1, True, 21)]
    s = r.snapshot()
    np.testing.assert_array_equal(np.asarray(s.storage.reward)[[6, 7, 0, 1, 2, 3]],
                                  [2, 3, 4, 0, -1, 0])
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


@pytest.mark.parametrize("capacity", [6, 7, 31])
@pytest.mark.parametrize("mutable", [False, True])
def test_coalesced_matches_sequential_and_never_invents_edges(capacity, mutable):
    bulk, serial = make(capacity, mutable=mutable), make(capacity)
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
        assert bulk._writer._owners == serial._writer._owners
        for a, b in zip(jax.tree.leaves(bulk.snapshot()), jax.tree.leaves(serial.snapshot())):
            np.testing.assert_array_equal(a, b)
        topology = np.asarray(bulk.snapshot().edge)
        assert len(bulk._writer._heads) == len(bulk._writer._owners) == len(previous)
        snapshot = bulk.snapshot()
        for pos, stream in bulk._writer._owners.items():
            head = bulk._writer._heads[stream]
            assert head.position == pos
            assert topology[pos] == replay.EMPTY
            np.testing.assert_array_equal(np.asarray(snapshot.storage.obs)[pos], head.observation)
            assert np.asarray(snapshot.storage.reward)[pos] == 0


@pytest.mark.parametrize("mutable", [False, True])
def test_first_message_close_and_snapshot_ownership(mutable):
    r = make(16, mutable=mutable)
    r._writer._rng = Positions(0, 5)
    a, b = 1, 2
    # Connecting/closing without sending a node never creates a head.
    r.append([(99, None)])
    assert not r._writer._heads and not r._writer._owners
    with pytest.raises(ValueError, match="first message"):
        r.append([(a, step(1))])
    assert not r._writer._heads and r.size == 0
    r.append([(a, start(0)), (a, step(1)), (a, None)])
    snapshot = r.snapshot()
    expected = jax.tree.map(lambda x: np.array(x, copy=True), snapshot)
    r.append([(b, start(100)), (b, step(101)), (b, step(102))])
    assert (101, 1, 1, True, 102) in rows(r)
    for a, b in zip(jax.tree.leaves(snapshot), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("mutable", [False, True])
def test_spare_cell_and_ordered_close(mutable):
    r = make(2, mutable=mutable)
    r.append([(1, start(10)), (1, step(11))])
    with pytest.raises(ValueError, match="spare cell"):
        r.append([(2, start(20))])
    assert rows(r) == [(10, 1, 1, True, 11)]
    r.append([(1, None), (2, start(20)), (2, step(21)), (2, None)])
    assert rows(r) == [(20, 1, 1, True, 21)]
    assert not r._writer._heads and not r._writer._owners


@pytest.mark.parametrize("mutable", [False, True])
def test_immediate_rewards_preserve_precision_without_relocation(mutable):
    r = make(8, mutable=mutable)
    # Only one placement: even an overflowing sum must not relocate the head.
    r._writer._rng = Positions(0)
    big = np.finfo(np.float32).max
    small = np.float32(0.125)
    r.append([(1, start(10)), (1, step(11, reward=big)),
              (1, step(12, reward=big)), (1, step(13, reward=small)),
              (1, step(14, reward=-small))])
    assert rows(r) == [(10, 1, big, True, 11), (11, 1, big, True, 12),
                       (12, 1, small, True, 13), (13, 1, -small, True, 14)]
    assert r._writer._heads[1].position == 4
    snapshot = r.snapshot()
    np.testing.assert_array_equal(np.asarray(snapshot.storage.reward)[:5],
                                  [big, big, small, -small, 0])


@pytest.mark.parametrize("mutable", [False, True])
def test_overwrite_clears_old_outgoing_rewards(mutable):
    r = make(4, mutable=mutable)
    r._writer._rng = Positions(0, 1)
    r.append([(1, start(0)), (1, step(1, reward=2.5)),
              (1, step(2, reward=-3.25)), (1, None)])
    # Overwriting node 1 removes both incident edges and their payloads.
    r.append([(2, start(99))])
    assert rows(r) == []
    np.testing.assert_array_equal(np.asarray(r.snapshot().storage.reward),
                                  np.zeros(4, np.float32))


@pytest.mark.parametrize("mutable", [False, True])
def test_staged_uploads_commit_in_order_without_exposing_unready_data(mutable, monkeypatch):
    from zoorkhaneh.engine.replay_runtime import _StagedPatch

    r = make(8, mutable=mutable)
    r._writer._rng = Positions(0)
    r.append([(1, start(0)), (1, step(1, reward=2))])
    r.stage([(1, step(2, reward=3))])
    r.stage([(1, step(3, reward=4, terminal=True)), (1, None)])
    assert not r.can_stage
    with pytest.raises(RuntimeError, match="queue is full"):
        r.stage([(2, start(10))])
    first, second = r._staged
    ready = {id(second)}
    monkeypatch.setattr(_StagedPatch, "is_ready", lambda patch: id(patch) in ready)
    # The second upload may finish first. Neither patch is visible yet.
    assert not r.commit_ready()
    assert rows(r) == [(0, 1, 2, True, 1)]
    _, batch = r.sample(jax.random.key(42), 256)
    assert set(np.asarray(batch.reward)[np.asarray(batch.valid)]) == {2}
    ready.clear()
    ready.add(id(first))
    assert r.commit_ready() and r.can_stage
    assert rows(r) == [(0, 1, 2, True, 1), (1, 1, 3, True, 2)]
    ready.add(id(second))
    assert r.commit_ready()
    assert rows(r) == [(0, 1, 2, True, 1), (1, 1, 3, True, 2),
                       (2, 1, 4, False, 0)]
    assert not r.commit_ready()
    assert not r._writer._heads


@pytest.mark.parametrize("mutable", [False, True])
def test_staged_eviction_and_close_only(mutable):
    r = make(2, mutable=mutable)
    r._writer._rng = Positions(0, 1)
    r.append([(1, start(0)), (1, step(1))])
    r.stage([(1, None)])
    assert r.can_stage and not r._staged
    r.stage([(2, start(2))])
    # The next head's placement evicts an old edge, but only on commit.
    assert rows(r) == [(0, 1, 1, True, 1)]
    r.stage([(2, step(3))])
    assert rows(r) == [(0, 1, 1, True, 1)]
    jax.block_until_ready(tuple(p.writes for p in r._staged))
    assert r.commit_ready()
    assert rows(r) == [(2, 1, 1, True, 3)]
    assert r.can_stage

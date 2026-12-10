import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import replay_io

from zoorkhaneh.engine import replay as r


def step(obs, reward, term=(False, False), trunc=(False, False), valid=(True, True)):
    return r.Step(
        jnp.array([10, 20], jnp.int32),
        jnp.array(reward, jnp.float32),
        jnp.array(obs, jnp.float32)[:, None],
        jnp.array(term),
        jnp.array(trunc),
        jnp.array(valid),
    )


def records(memory):
    b = replay_io.export(memory)
    assert int(memory.index.size) == len(b.reward)
    return sorted(zip(b.obs[:, 0], b.act, b.reward, b.bootstrap, b.next_obs[:, 0]))


def test_terminal_truncation_and_invalid_reset_tick():
    m = r.init(jnp.array([[0.0], [100.0]]), 6, (), jnp.int32)
    append = jax.jit(r.append)
    m = append(m, step([1, 101], [2, 3]))
    # Terminal successor is the reset observation; cumulative reward survives.
    m = append(m, step([50, 102], [4, 5], (True, False)))
    m = append(m, step([51, 103], [7, 9], trunc=(False, True)))
    m = append(m, step([52, 150], [8, 0], valid=(True, False)))
    assert records(m) == [
        (0, 10, 2, True, 1),
        (1, 10, 4, False, 0),
        (50, 10, 7, True, 51),
        (51, 10, 8, True, 52),
        (100, 20, 3, True, 101),
        (101, 20, 5, True, 102),
        (102, 20, 9, True, 103),
    ]
    assert int(m.index.cursor) == 4
    np.testing.assert_array_equal(m.storage.reward[:5], [0, 2, 6, 13, 21])
    np.testing.assert_array_equal(m.storage.reward[6:11], [0, 3, 8, 17, 0])


@pytest.mark.parametrize("spacing", [2, 3, 5, 11])
def test_global_wraparound_against_independent_histories(spacing):
    m = r.init(jnp.array([[0.0], [1000.0]]), spacing, (), jnp.int32)
    histories = [[(0.0, None)], [(1000.0, None)]]
    rng = np.random.default_rng(42)
    append = jax.jit(r.append)
    stalled = np.zeros(2, bool)
    for t in range(1, 100):
        valid = ~stalled
        closed = valid & (rng.random(2) < 0.35)
        term = closed & (rng.random(2) < 0.5)
        trunc = closed & ~term
        sn = [2 * t, 1000 + 2 * t]
        rewards = np.where(valid, rng.integers(-10, 10, 2), 0)
        m = append(m, step(sn, rewards, term, trunc, valid))
        for i, h in enumerate(histories):
            if valid[i]:
                h[-1] = (h[-1][0], (10 * (i + 1), rewards[i], not term[i],
                                    0 if term[i] else sn[i]))
            h.append((sn[i], None))
            del h[:-spacing]
        stalled = trunc
        want = sorted((s, *edge) for h in histories for s, edge in h if edge is not None)
        assert records(m) == want
        assert int(m.index.cursor) == t % (spacing * 2)


@pytest.mark.parametrize("ticks", [0, 1, 3, 4, 5, 9, 17])
@pytest.mark.parametrize("temporal_size", [1, 4, 12])
def test_temporal_windows_only_link_real_successors(ticks, temporal_size):
    m = r.init(jnp.array([[0.0], [1000.0]]), 5, (), jnp.int32)
    append = jax.jit(r.append)
    for t in range(ticks):
        m = append(m, step([t + 1, 1001 + t], [2, 3]))
    _, indices = r.sample_indices(m.index, jax.random.key(42), 256, temporal_size)
    b = r.gather(m, indices)
    assert b.obs.shape == (256, temporal_size + 1, 1)
    assert b.act.shape == (256, temporal_size)
    mask = np.asarray(b.valid)
    obs = np.asarray(b.obs)[..., 0]
    np.testing.assert_array_equal((obs[:, 1:] - obs[:, :-1])[mask], np.ones(mask.sum()))
    valid_obs = obs[:, :-1][mask]
    np.testing.assert_array_equal(np.asarray(b.reward)[mask], np.where(valid_obs < 1000, 2, 3))
    if ticks >= 4:
        np.testing.assert_array_equal(np.asarray(indices[:, 1:]), (np.asarray(indices[:, :-1]) + 1) % 10)
    # No unwritten slots sampled, and all occupied slots are reachable.
    extent = min(ticks + 1, 5)
    occupied = set(range(extent)) | set(range(5, 5 + extent))
    assert set(np.asarray(indices).ravel()) == occupied


def test_uniform_window_marginals():
    m = r.init(jnp.array([[0.0], [100.0]]), 6, (), jnp.int32)
    m = r.append(m, step([1, 101], [2, 3]))
    m = r.append(m, step([2, 102], [4, 5]))
    _, indices = r.sample_indices(m.index, jax.random.key(42), 12000, 5)
    for t in range(6):
        _, counts = np.unique(np.asarray(indices[:, t]), return_counts=True)
        assert len(counts) == 6
        assert np.all((1800 < counts) & (counts < 2200))


def test_donated_chunk():
    m = r.init(jnp.array([[0.0], [100.0]]), 4, (), jnp.int32)
    steps = jax.tree.map(lambda *xs: jnp.stack(xs),
                         step([1, 101], [2, 3]), step([2, 102], [4, 5]))
    m = r.append_many(m, steps)
    assert len(records(m)) == 4


@pytest.mark.parametrize("spacing", [2, 3])
def test_smallest_ring_preserves_terminal(spacing):
    m = r.init(jnp.array([[0.0], [100.0]]), spacing, (), jnp.int32)
    for t in range(5):
        m = r.append(m, step([t + 1, 101 + t], [1, 1], (True, True)))
        assert int(m.index.size) == min(t + 1, spacing - 1) * 2
        assert not any(row[3] for row in records(m))


@pytest.mark.parametrize("spacing", [2, 5])
def test_ref_ring_matches_donated_ring(spacing):
    initial = jnp.array([[0.0], [100.0]])
    memory = r.init(initial, spacing, (), jnp.int32)
    mutable = r.as_refs(r.init(initial, spacing, (), jnp.int32))
    key = jax.random.key(42)
    for t in range(0, 24, 3):
        steps = jax.tree.map(
            lambda *xs: jnp.stack(xs),
            *[step([k + 1, 101 + k], [k - 4, k + 2],
                   (k % 3 == 0, k % 5 == 0),
                   valid=(k % 4 != 0, k % 3 != 0))
              for k in range(t, t + 3)],
        )
        memory = r.append_many(memory, steps)
        r.append_many_ref(mutable, steps)
        actual = r.snapshot_refs(mutable)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(memory)):
            np.testing.assert_array_equal(a, b)
        ka, ba = r.sample(mutable, key, 128, 4)
        kb, bb = r.sample(memory, key, 128, 4)
        np.testing.assert_array_equal(jax.random.key_data(ka), jax.random.key_data(kb))
        for a, b in zip(ba, bb):
            np.testing.assert_array_equal(a, b)
        key = kb


def test_refs_preserve_ring_device_outside_default_context():
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        memory = r.init(jax.device_put(np.array([[0.0], [100.0]], np.float32), cpu),
                        4, (), jnp.int32)
        steps = jax.tree.map(lambda x: jax.device_put(x[None], cpu), step([1, 101], [2, 3]))
    with jax.default_device(jax.devices()[0]):
        mutable = r.as_refs(memory)
        r.append_many_ref(mutable, steps)
        snapshot = r.snapshot_refs(mutable)
    for leaf in jax.tree.leaves(snapshot):
        assert leaf.device == cpu
    with jax.default_device(cpu):
        assert records(snapshot) == [(0, 10, 2, True, 1), (100, 20, 3, True, 101)]


def test_lane_capacity_controls_allocation():
    m = r.init(jnp.array([[10.0], [20.0], [30.0]]), 7)
    assert m.index.edge.shape == (21,)
    assert m.storage.obs.shape == (21, 1)
    np.testing.assert_array_equal(m.storage.obs[::7, 0], [10, 20, 30])


def test_two_node_ring_truncation_padding_evicts_last_edge():
    m = r.init(jnp.array([[0.0], [100.0]]), 2, (), jnp.int32)
    m = r.append(m, step([1, 101], [2, 3], trunc=(True, True)))
    assert records(m) == [(0, 10, 2, True, 1), (100, 20, 3, True, 101)]
    m = r.append(m, step([50, 150], [0, 0], valid=(False, False)))
    assert records(m) == []
    _, batch = r.sample(m, jax.random.key(42), 16, 5)
    assert not np.any(batch.valid)
    m = r.append(m, step([51, 151], [4, 5]))
    assert records(m) == [(50, 10, 4, True, 51), (150, 20, 5, True, 151)]

import jax
import jax.numpy as jnp
import numpy as np

from zoorkhaneh import replay as r


def step(obs, reward, term=(False, False), trunc=(False, False), reset=None):
    obs = jnp.array(obs, dtype=jnp.float32)[:, None]
    return r.Step(
        jnp.array([10, 20], jnp.int32),
        jnp.array(reward, jnp.float32),
        obs,
        jnp.array(term),
        jnp.array(trunc),
        obs if reset is None else jnp.array(reset, jnp.float32)[:, None],
    )


def records(memory):
    edge = np.asarray(memory.index.edge)
    rows, lanes = np.where(edge & r.LINK_BIT)
    b = r.gather(memory, (jnp.asarray(rows), jnp.asarray(lanes)))
    assert int(memory.index.size) == len(rows)
    return sorted(
        zip(
            np.asarray(b.obs)[:, 0],
            np.asarray(b.act),
            np.asarray(b.reward),
            np.asarray(b.bootstrap),
            np.asarray(b.next_obs)[:, 0],
        )
    )


def test_terminal_truncation_and_independent_resets():
    m = r.init(jnp.array([[0.0], [100.0]]), 12, (), jnp.int32)
    append = jax.jit(r.append)
    m = append(m, step([1, 101], [2, 3]))
    m = append(m, step([2, 102], [4, 5], (True, False), reset=[50, 102]))
    m = append(m, step([51, 103], [7, 9], trunc=(False, True), reset=[51, 150]))
    assert records(m) == [
        (0, 10, 2, True, 1),
        (1, 10, 4, False, 2),
        (50, 10, 7, True, 51),
        (100, 20, 3, True, 101),
        (101, 20, 5, True, 102),
        (102, 20, 9, True, 103),
    ]
    _, b = r.sample(m, jax.random.key(42), 4096)
    assert set(np.asarray(b.obs)[:, 0]) == {0, 1, 50, 100, 101, 102}
    for x in [0, 1, 50, 100, 101, 102]:
        assert 500 < (np.asarray(b.obs)[:, 0] == x).sum() < 850


def test_wraparound_reference():
    rows, lanes = 5, 2
    m = r.init(jnp.array([[0.0], [1000.0]]), rows * lanes, (), jnp.int32)
    histories = [[(0.0, None)], [(1000.0, None)]]
    rng = np.random.default_rng(42)
    append = jax.jit(r.append)
    for t in range(1, 100):
        closed = rng.random(lanes) < 0.35
        term = closed & (rng.random(lanes) < 0.5)
        sn = [2 * t, 1000 + 2 * t]
        reset = [x + 1 for x in sn]
        rewards = [int(x) for x in rng.integers(-10, 10, lanes)]
        m = append(m, step(sn, rewards, tuple(term), tuple(closed & ~term), reset))
        for i, h in enumerate(histories):
            h[-1] = (h[-1][0], (10 * (i + 1), rewards[i], not term[i], sn[i]))
            h.append((sn[i], None))
            if closed[i]:
                h.append((reset[i], None))
            del h[:-rows]
        want = sorted(
            (s, *edge) for h in histories for s, edge in h if edge is not None
        )
        assert records(m) == want


def test_donated_chunk():
    m = r.init(jnp.array([[0.0], [100.0]]), 8, (), jnp.int32)
    steps = jax.tree.map(
        lambda *xs: jnp.stack(xs), step([1, 101], [2, 3]), step([2, 102], [4, 5])
    )
    m = r.append_many(m, steps)
    assert len(records(m)) == 4


def test_smallest_ring_preserves_terminal():
    m = r.init(jnp.array([[0.0], [100.0]]), 6, (), jnp.int32)
    for t in range(5):
        m = r.append(
            m,
            step(
                [2 * t + 1, 101 + 2 * t],
                [1, 1],
                (True, True),
                reset=[2 * t + 2, 102 + 2 * t],
            ),
        )
        assert int(m.index.size) == 2
        assert not any(row[3] for row in records(m))


def test_ref_ring_matches_donated_ring():
    initial = jnp.array([[0.0], [100.0]])
    memory = r.init(initial, 10, (), jnp.int32)
    mutable = r.as_refs(r.init(initial, 10, (), jnp.int32))
    key = jax.random.key(42)

    # Repeated wraparound, independent resets and simultaneous end flags.
    for t in range(0, 24, 3):
        steps = jax.tree.map(
            lambda *xs: jnp.stack(xs),
            *[
                step(
                    [2 * k + 1, 101 + 2 * k],
                    [k - 4, k + 2],
                    (k % 3 == 0, k % 5 == 0),
                    (k % 4 == 0, k % 2 == 0),
                    [2 * k + 2, 102 + 2 * k],
                )
                for k in range(t, t + 3)
            ],
        )
        memory = r.append_many(memory, steps)
        r.append_many_ref(mutable, steps)
        actual = r.snapshot_refs(mutable)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(memory)):
            np.testing.assert_array_equal(a, b)
        ka, ba = r.sample(mutable, key, 128)
        kb, bb = r.sample(memory, key, 128)
        np.testing.assert_array_equal(jax.random.key_data(ka), jax.random.key_data(kb))
        for a, b in zip(ba, bb):
            np.testing.assert_array_equal(a, b)
        key = kb


def test_refs_preserve_ring_device_outside_default_context():
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        memory = r.init(jax.device_put(np.array([[0.0], [100.0]], np.float32), cpu),
                        8, (), jnp.int32)
        steps = jax.tree.map(
            lambda x: jax.device_put(x[None], cpu), step([1, 101], [2, 3])
        )

    # On a GPU machine the default backend differs from the ring's CPU.
    # This reproduces the trainer's original mixed-device Ref failure.
    with jax.default_device(jax.devices()[0]):
        mutable = r.as_refs(memory)
        r.append_many_ref(mutable, steps)
        snapshot = r.snapshot_refs(mutable)
    for leaf in jax.tree.leaves(snapshot):
        assert leaf.device == cpu
    with jax.default_device(cpu):
        assert records(snapshot) == [(0, 10, 2, True, 1), (100, 20, 3, True, 101)]

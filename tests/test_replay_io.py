import jax
import numpy as np
import pytest

from zoorkhaneh import replay_io

from zoorkhaneh.engine import replay


def batch():
    return replay.Batch(
        np.array([[0], [1], [10], [11], [20]], np.float32),
        np.array([0, 1, 2, 0, 1], np.int32),
        np.array([1, 2, -3, 4, 5], np.float32),
        np.array([True, False, True, True, True]),
        np.array([[1], [2], [11], [12], [21]], np.float32),
    )


def rows(b):
    return sorted(
        zip(
            np.asarray(b.obs)[:, 0],
            np.asarray(b.act).tolist(),
            np.asarray(b.reward),
            np.asarray(b.bootstrap),
            np.where(b.bootstrap, np.asarray(b.next_obs)[:, 0], 0),
        )
    )


@pytest.mark.parametrize("lanes", [1, 2, 8])
def test_roundtrip_and_live_append(tmp_path, lanes):
    path = tmp_path / "demo.npz"
    b = batch()
    replay_io.save(path, b, "env")
    with pytest.raises(ValueError, match="incompatible"):
        replay_io.load(path, "different-env")
    loaded = replay_io.load(path, "env")
    initial = np.arange(100, 100 + lanes, dtype=np.float32)[:, None]
    m = replay_io.seed(
        initial,
        16,
        loaded,
        action_dim=3,
        discrete=True,
        device=jax.devices("cpu")[0],
    )
    assert rows(replay_io.export(m)) == rows(b)
    assert int(m.index.size) == 5
    step = replay.Step(
        np.zeros(lanes, np.int32),
        np.ones(lanes, np.float32),
        initial + 1,
        np.zeros(lanes, bool),
        np.zeros(lanes, bool),
        np.ones(lanes, bool),
    )
    m = jax.jit(replay.append)(m, step)
    assert rows(replay_io.export(m)) == sorted(
        rows(b) + [(float(s[0]), 0, 1.0, True, float(s[0] + 1)) for s in initial]
    )
    _, drawn = replay.sample(m, jax.random.key(1), 128)
    assert set(np.asarray(drawn.obs)[:, :-1, 0][np.asarray(drawn.valid)]) <= set(
        np.asarray(replay_io.export(m).obs)[:, 0]
    )


def test_continuous_and_capacity(tmp_path):
    b = batch()._replace(act=np.array([[-1], [0.5], [0], [1], [-0.5]], np.float32))
    path = tmp_path / "continuous.npz"
    replay_io.save(path, b, "env")
    cpu = jax.devices("cpu")[0]
    with pytest.raises(ValueError, match="increase --lane-capacity"):
        replay_io.seed([[99]], 3, b, action_dim=1, discrete=False, device=cpu)
    m = replay_io.seed(
        [[99]],
        16,
        replay_io.load(path, "env"),
        action_dim=1,
        discrete=False,
        device=cpu,
    )
    assert rows(replay_io.export(m)) == rows(b)
    np.testing.assert_array_equal(replay_io.export(m).next_obs[~b.bootstrap], 0)
    with pytest.raises(ValueError, match="normalized"):
        replay_io.save(path, b._replace(act=b.act * 2), "env")


def test_full_ring_export_and_seed():
    cpu = jax.devices("cpu")[0]
    m = replay.init(np.array([[0.0]], np.float32), 4, (), np.int32)
    for t in range(7):
        step = replay.Step(
            np.array([0], np.int32),
            np.array([1.0], np.float32),
            np.array([[t + 1]], np.float32),
            np.array([False]),
            np.array([False]),
            np.array([True]),
        )
        m = jax.jit(replay.append)(m, step)
    b = replay_io.export(m)
    assert rows(b) == [
        (4.0, 0, 1.0, True, 5.0),
        (5.0, 0, 1.0, True, 6.0),
        (6.0, 0, 1.0, True, 7.0),
    ]
    seeded = replay_io.seed([[100]], 5, b, action_dim=1, discrete=True, device=cpu)
    assert rows(replay_io.export(seeded)) == rows(b)
    assert int(seeded.index.extent) == 5
    # First live append wraps and evicts the oldest imported edge.
    seeded = jax.jit(replay.append)(
        seeded, step._replace(next_obs=np.array([[101.0]], np.float32))
    )
    assert int(seeded.index.size) == 3
    assert rows(replay_io.export(seeded))[-1] == (100.0, 0, 1.0, True, 101.0)


@pytest.mark.parametrize("field,value,message", [
    ("bootstrap", np.ones(5, np.int32), "bootstrap: expected dtype bool, got int32"),
    ("obs", np.zeros((5, 1), np.float64), "obs: expected dtype float32, got float64"),
    ("act", np.zeros(4, np.int32), "act: expected 5 transitions, got 4"),
    ("reward", np.array([0, 1, 2, np.nan, 4], np.float32), "reward: nonfinite value nan at index (3,)"),
])
def test_archive_validation_identifies_field(tmp_path, field, value, message):
    b = batch()._replace(**{field: value})
    path = tmp_path / "bad.npz"
    with pytest.raises(ValueError) as error:
        replay_io.save(path, b, "env")
    assert str(error.value) == message
    np.savez(path, version=np.int32(1), env_id=np.asarray("env"), **b._asdict())
    with pytest.raises(ValueError) as error:
        replay_io.load(path, "env")
    assert str(path) in str(error.value)
    assert message in str(error.value)


def test_two_node_archive_can_hold_one_terminal_edge():
    cpu = jax.devices("cpu")[0]
    terminal = replay.Batch(
        np.array([[10]], np.float32), np.array([0], np.int32),
        np.array([3], np.float32), np.array([False]),
        np.array([[11]], np.float32),
    )
    memory = replay_io.seed([[99]], 2, terminal, action_dim=1, discrete=True, device=cpu)
    assert rows(replay_io.export(memory)) == rows(terminal)
    # A bootstrapping transition needs its actual successor AND the new
    # collector's initial node; this particular archive does not fit.
    with pytest.raises(ValueError, match="needs at least 3 nodes"):
        replay_io.seed([[99]], 2, terminal._replace(bootstrap=np.array([True])),
                       action_dim=1, discrete=True, device=cpu)

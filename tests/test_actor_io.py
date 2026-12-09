import jax
import numpy as np
import pytest

from zoorkhaneh import actor_io, collector, rmrl


@pytest.mark.parametrize("architecture,obs_dim", [("silu", 4), ("cnn", 32 * 32)])
def test_atomic_actor_snapshot_roundtrip(tmp_path, architecture, obs_dim):
    cpu = jax.devices("cpu")[0]
    model = rmrl.Model(obs_dim, 5, True, (16, 16), architecture=architecture)
    with jax.default_device(cpu):
        for version in (0, 42):
            actor = rmrl.init(model, jax.random.key(version)).actor
            snapshot = collector.ActorSnapshot(version, actor)
            path = tmp_path / "actor.npz"
            actor_io.save(path, "example-v0", model, snapshot)
            loaded = actor_io.load(path, cpu)
            assert loaded.env == "example-v0"
            assert loaded.model == model
            assert loaded.snapshot.version == version
            for actual, expected in zip(
                jax.tree.leaves(loaded.snapshot.actor), jax.tree.leaves(actor)
            ):
                np.testing.assert_array_equal(actual, expected)
    assert list(tmp_path.iterdir()) == [path]

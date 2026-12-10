import jax
import numpy as np
import pytest

from zoorkhaneh import actor_io, collector
from zoorkhaneh.model import ModelSpec


@pytest.mark.parametrize("module,obs_dim", [("mlp", 4), ("carracing", 1024)])
def test_atomic_actor_snapshot_roundtrip(tmp_path, module, obs_dim):
    cpu = jax.devices("cpu")[0]
    model = ModelSpec("zoorkhaneh.models." + module, (obs_dim,), 5)
    with jax.default_device(cpu):
        for version in (0, 42):
            actor = model.build().init(jax.random.key(version))
            path = tmp_path / "actor.npz"
            actor_io.save(path, "example-v0", model, collector.ActorSnapshot(version, actor))
            loaded = actor_io.load(path, cpu)
            assert loaded.env == "example-v0"
            assert loaded.model == model
            assert loaded.snapshot.version == version
            for actual, expected in zip(jax.tree.leaves(loaded.snapshot.actor), jax.tree.leaves(actor)):
                np.testing.assert_array_equal(actual, expected)
    assert list(tmp_path.iterdir()) == [path]

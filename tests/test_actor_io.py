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


@pytest.mark.parametrize("module,obs_dim,architecture,hidden", [
    ("mlp", 4, "silu", (64, 64)),
    ("carracing", 1024, "cnn", (256, 256)),
])
def test_legacy_latent_snapshot_matches_original_forward(tmp_path, module, obs_dim, architecture, hidden):
    import json

    import jax.numpy as jnp

    cpu = jax.devices("cpu")[0]
    spec = ModelSpec("zoorkhaneh.models." + module, (obs_dim,), 5)
    with jax.default_device(cpu):
        policy = spec.build()
        params = policy.init(jax.random.key(1))
        # The old latent actor held one Weights object: convolutional layers
        # followed by dense layers, with an empty normalization tuple.
        affine = (*params.encoder, *params.decoder)
        metadata = dict(
            format=1, env="example-v0", version=7,
            model=dict(obs_dim=obs_dim, action_dim=5, discrete=True,
                       architecture=architecture, hidden=hidden,
                       initializer="native", critic="latent", latent_dim=1),
            layout=[(len(affine), 0)],
        )
        path = tmp_path / "legacy.npz"
        np.savez(path, *(np.asarray(x) for pair in affine for x in pair),
                 metadata=np.asarray(json.dumps(metadata)))
        loaded = actor_io.load(path, cpu)
        assert loaded.model == spec
        obs = jax.random.normal(jax.random.key(2), (3, obs_dim))
        latent = jax.random.normal(jax.random.key(3), (3, 1))
        x = obs
        if architecture == "cnn":
            side = int(obs_dim**.5)
            x = x.reshape(3, side, side, 1)
            for w, b in affine[:3]:
                x = jax.nn.silu(jax.lax.conv_general_dilated(
                    x, w, (2, 2), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
                ) + b)
            x = x.reshape(3, -1)
            affine = affine[3:]
        x = jnp.concatenate((x, latent), -1)
        for w, b in affine[:-1]:
            x = jax.nn.silu(x @ w + b)
        w, b = affine[-1]
        expected = x @ w + b
        actual = jax.vmap(policy.action_values, in_axes=(None, 0, 0))(
            loaded.snapshot.actor, obs, latent
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

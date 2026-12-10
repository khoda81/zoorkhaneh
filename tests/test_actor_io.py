import gymnasium as gym
import jax
import numpy as np
import pytest
from zoorkhaneh.collectors import gymnasium as collector
from zoorkhaneh.model import ModelSpec

from zoorkhaneh import actor_io


@pytest.mark.parametrize("module,obs_dim", [("mlp", 4), ("carracing", 1024)])
def test_atomic_actor_snapshot_roundtrip(tmp_path, module, obs_dim):
    cpu = jax.devices("cpu")[0]
    space = gym.spaces.Box(0, 1, (obs_dim,), dtype=np.float32)
    model = ModelSpec.from_space("zoorkhaneh.models." + module, space, 5)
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
        metadata = {
            "format": 1, "env": "example-v0", "version": 7,
            "model": {"obs_dim": obs_dim, "action_dim": 5, "discrete": True,
                       "architecture": architecture, "hidden": hidden,
                       "initializer": "native", "critic": "latent", "latent_dim": 1},
            "layout": [(len(affine), 0)],
        }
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


def test_box_metadata_roundtrip():
    import json
    from dataclasses import asdict

    space = gym.spaces.Box(
        low=np.array([-np.inf, -2, 0], np.float32),
        high=np.array([np.inf, 3, 10], np.float32),
    )
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", space, 2)
    restored = ModelSpec.from_dict(json.loads(json.dumps(asdict(spec), allow_nan=False)))
    assert restored == spec
    assert hash(restored) == hash(spec)
    assert restored.observation_space() == space
    assert restored.build().encoder.embed_dim == 3
    integer = gym.spaces.Box(0, 255, (2, 2), dtype=np.uint8)
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", integer, 2)
    assert spec.observation_space() == integer
    assert spec.obs_low == (0,) and spec.obs_high == (255,)


def test_model_factory_receives_observation_space(monkeypatch):
    from types import SimpleNamespace

    from zoorkhaneh.models.mlp import make_policy

    from zoorkhaneh import model

    space = gym.spaces.Box(-1, 2, (4,), dtype=np.float32)
    def factory(observation_space, num_actions):
        assert observation_space is space
        return make_policy(observation_space, num_actions)

    monkeypatch.setattr(model, "import_module", lambda _: SimpleNamespace(make_policy=factory))
    spec = ModelSpec.from_space("example_model", space, 2)
    assert spec.build(space).num_actions == 2


def test_download_uses_existing_snapshot_format(monkeypatch):
    from io import BytesIO
    from urllib import request

    cpu = jax.devices("cpu")[0]
    spec = ModelSpec("zoorkhaneh.models.mlp", (4,), 2)
    with jax.default_device(cpu):
        params = spec.build().init(jax.random.key(42))
    payload = actor_io.dumps("CartPole-v1", spec, collector.ActorSnapshot(17, params))

    def open_url(url, *, timeout):
        assert url == "http://localhost:8080/policy"
        assert timeout == 30
        return BytesIO(payload)

    monkeypatch.setattr(request, "urlopen", open_url)
    loaded = actor_io.download("http://localhost:8080/policy", cpu)
    assert loaded.env == "CartPole-v1" and loaded.snapshot.version == 17
    for actual, expected in zip(jax.tree.leaves(loaded.snapshot.actor), jax.tree.leaves(params)):
        np.testing.assert_array_equal(actual, expected)

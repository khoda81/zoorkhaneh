import gymnasium as gym
import jax
import numpy as np
import pytest
from zoorkhaneh import actor_io
from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.collectors import gymnasium as collector
from zoorkhaneh.model import ModelSpec


@pytest.mark.parametrize("module,obs_dim", [("mlp", 4), ("carracing", 1024)])
def test_atomic_actor_snapshot_roundtrip(tmp_path, module, obs_dim):
    cpu = jax.devices("cpu")[0]
    space = gym.spaces.Box(0, 1, (obs_dim,), dtype=np.float32)
    model = ModelSpec.from_space("zoorkhaneh.models." + module, space, 5)
    with jax.default_device(cpu):
        for version in (0, 42):
            p = 1 if version == 0 else 1e-12
            actor = model.build(jax.random.key(version), p=p)
            path = tmp_path / "actor.npz"
            actor_io.save(path, "example-v0", model, collector.ActorSnapshot(version, actor))
            loaded = actor_io.load(path, cpu)
            assert loaded.env == "example-v0"
            assert loaded.model == model
            assert loaded.snapshot.version == version
            assert loaded.snapshot.actor.p == p
            for actual, expected in zip(jax.tree.leaves(loaded.snapshot.actor), jax.tree.leaves(actor)):
                np.testing.assert_array_equal(actual, expected)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, "zoorkhaneh/1", "zoorkhaneh/3"])
def test_rejects_all_other_formats(tmp_path, version):
    import json
    path = tmp_path / "unsupported.npz"
    np.savez(path, metadata=json.dumps({"format": version}))
    with pytest.raises(ValueError, match="unsupported archive format"):
        actor_io.load(path, jax.devices("cpu")[0])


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
    policy = restored.build(jax.random.key(0), p=.01)
    assert isinstance(policy, DiscretePolicy)
    assert policy.encoder.embed_dim == 3
    integer = gym.spaces.Box(0, 255, (2, 2), dtype=np.uint8)
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", integer, 2)
    assert spec.observation_space() == integer
    assert spec.obs_tree.low == (0,) and spec.obs_tree.high == (255,)


def test_model_factory_receives_observation_space(monkeypatch):
    from types import SimpleNamespace

    from zoorkhaneh import model
    from zoorkhaneh.models.mlp import make_policy

    space = gym.spaces.Box(-1, 2, (4,), dtype=np.float32)
    def factory(key, observation_space, num_actions, *, p):
        assert observation_space is space
        assert num_actions == 2
        return make_policy(key, observation_space, num_actions, p=p)

    monkeypatch.setattr(model, "import_module", lambda _: SimpleNamespace(make_policy=factory))
    spec = ModelSpec.from_space("example_model", space, 2)
    assert spec.build(jax.random.key(0), space, p=.7).p == .7


def test_download_uses_existing_snapshot_format(monkeypatch):
    from io import BytesIO
    from urllib import request

    cpu = jax.devices("cpu")[0]
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,)), 2)
    with jax.default_device(cpu):
        params = spec.build(jax.random.key(42), p=.01)
    payload = actor_io.dumps("CartPole-v1", spec, collector.ActorSnapshot(17, params))

    def open_url(url, *, timeout):
        assert url == "http://localhost:10155/policy"
        assert timeout == 30
        return BytesIO(payload)

    monkeypatch.setattr(request, "urlopen", open_url)
    loaded = actor_io.download("http://localhost:10155/policy", cpu)
    assert loaded.env == "CartPole-v1" and loaded.snapshot.version == 17
    for actual, expected in zip(jax.tree.leaves(loaded.snapshot.actor), jax.tree.leaves(params)):
        np.testing.assert_array_equal(actual, expected)


def test_structured_actor_metadata_and_environment_override():
    from types import SimpleNamespace

    from zoorkhaneh.model import actor_environment
    from zoorkhaneh.observation import ObservationCodec

    space = gym.spaces.Dict({
        "image": gym.spaces.Box(0, 255, (2, 2), np.uint8),
        "state": gym.spaces.Tuple((gym.spaces.Box(-1, 1, (3,), np.float32),)),
    })
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", space, 2)
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        policy = spec.build(jax.random.key(42), p=.01)
        loaded = actor_io.loads(actor_io.dumps("original-v0", spec,
                               collector.ActorSnapshot(17, policy)), cpu)
        assert loaded.model == spec and hash(loaded.model) == hash(spec)
        assert loaded.model.observation_space() == space
        codec = ObservationCodec(spec.storage_spec())
        obs = codec.normalize(space.sample())
        assert isinstance(policy, DiscretePolicy)
        assert isinstance(loaded.snapshot.actor, DiscretePolicy)
        z = jax.device_put(np.array([0.75], np.float32), cpu)
        np.testing.assert_array_equal(
            loaded.snapshot.actor.values_at(obs, z),
            policy.values_at(obs, z),
        )
        with pytest.warns(UserWarning, match="overriding actor environment"):
            assert actor_environment(loaded.env, "new-v0") == "new-v0"
        spec.validate_environment(SimpleNamespace(observation_space=space, action_space=gym.spaces.Discrete(2)))
        with pytest.raises(ValueError, match="spaces do not match"):
            spec.validate_environment(SimpleNamespace(observation_space=space, action_space=gym.spaces.Discrete(3)))


def test_reject_incomplete_or_incompatible_archives(tmp_path):
    import json

    cpu = jax.devices("cpu")[0]
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,)), 2)
    params = spec.build(jax.random.key(42), p=.01)
    path = tmp_path / "policy.npz"
    actor_io.save(path, "example", spec, collector.ActorSnapshot(0, params))
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)
    meta = json.loads(values["metadata"].item())
    assert meta["format"] == "zoorkhaneh/2" and meta["p"] == 0.01
    for bad in [
        {k: v for k, v in meta.items() if k != "p"},
        meta | {"version": -1},
        meta | {"model": meta["model"] | {"extra": "unexpected"}},
        meta | {"kind": "checkpoint"},
        meta | {"trees": {}},
    ]:
        np.savez(path, allow_pickle=False, **(values | {"metadata": json.dumps(bad)}))
        with pytest.raises(ValueError):
            actor_io.load(path, cpu)
    for bad in [
        values | {"policy.0": values["policy.0"].astype(np.float64)},
        values | {"policy.0": values["policy.0"][:0]},
        values | {"other": 1},
        {k: v for k, v in values.items() if k != "policy.0"},
    ]:
        np.savez(path, allow_pickle=False, **bad)
        with pytest.raises(ValueError):
            actor_io.load(path, cpu)


def test_refresh_requires_compatible_model_and_environment():
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,)), 2)
    current = actor_io.ActorFile("original", spec, collector.ActorSnapshot(0, spec.build(jax.random.key(0), p=.8)))
    other = ModelSpec.from_space(spec.module, spec.observation_space(), 3)
    with pytest.raises(ValueError, match="architecture changed"):
        current.validate_refresh(current._replace(model=other), None)
    renamed = current._replace(env="renamed")
    with pytest.raises(ValueError, match="environment changed"):
        current.validate_refresh(renamed, None)
    with pytest.warns(UserWarning, match="overriding actor environment"):
        current.validate_refresh(renamed, "original")

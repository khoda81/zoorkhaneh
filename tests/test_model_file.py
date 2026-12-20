"""Standalone model source identity is carried by the actor snapshot."""
import json
from dataclasses import asdict
from hashlib import sha256

import gymnasium as gym
import jax
import numpy as np
import pytest
from zoorkhaneh import actor_io
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.model import ModelSpec

SOURCE = '''from dataclasses import dataclass
from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.models.layers import DenseDecoder, IdentityEncoder

@dataclass(frozen=True)
class Encoder(IdentityEncoder):
    pass

def make_policy(observation_space, num_actions, *, gamma):
    return DiscretePolicy.create(num_actions, Encoder(observation_space.shape),
        lambda d, a: DenseDecoder((8,), d, a), gamma=gamma, latent_dim=1)
'''


def test_direct_file_roundtrip_and_hash_even_with_cached_layout(tmp_path, monkeypatch):
    path = tmp_path / 'my experiment.py'
    path.write_text(SOURCE)
    monkeypatch.chdir(tmp_path)
    space = gym.spaces.Box(-1, 1, (4,), np.float32)
    spec = ModelSpec.from_space('./my experiment.py', space, 2)
    assert spec.module == str(path.resolve())
    assert spec.source_sha256 == sha256(path.read_bytes()).hexdigest()
    assert spec == ModelSpec.from_dict(json.loads(json.dumps(asdict(spec))))
    policy = spec.build(gamma=.99)
    params = policy.init(jax.random.key(0))
    payload = actor_io.dumps('example-v0', spec, ActorSnapshot(2, params, 0.99))
    # Consumers need not start from the trainer's cwd or put the file on sys.path.
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    cpu = jax.devices('cpu')[0]
    restored = actor_io.loads(payload, cpu)
    assert restored.model == spec
    assert type(restored.build().encoder).__name__ == 'Encoder'
    x = np.zeros(4, np.float32)
    z = np.array([0.75], np.float32)
    np.testing.assert_array_equal(
        restored.build().action_values(restored.snapshot.actor, x, z),
        policy.action_values(jax.device_put(params, cpu), x, z),
    )
    # Even same-shape architectural edits must be detected on refresh.
    path.write_text(SOURCE.replace('latent_dim=1', 'latent_dim=1 + 0'))
    with pytest.raises(ValueError, match='source hash mismatch'):
        spec.build(gamma=.99)
    with pytest.raises(ValueError, match='source hash mismatch'):
        actor_io.loads(payload, cpu)
    path.unlink()
    with pytest.raises(ValueError, match='source unavailable'):
        actor_io.loads(payload, cpu)

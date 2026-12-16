from types import SimpleNamespace

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from zoorkhaneh import model
from zoorkhaneh.collectors.gymnasium import ActionSpace
from zoorkhaneh.engine import replay
from zoorkhaneh.models.layers import CNNEncoder, DenseDecoder, SumEncoder
from zoorkhaneh.models.mlp import make_policy


@pytest.mark.parametrize("shape", [(63,), (16,), (65,)])
def test_cnn_shape_contract(shape):
    with pytest.raises(AssertionError):
        _ = CNNEncoder(shape, (16, 32, 64)).embed_dim


@pytest.mark.parametrize("capacity", [0, 1, 2**31])
def test_ring_capacity_contract(capacity):
    with pytest.raises(ValueError):
        replay.flat_init(capacity, (4,))


@pytest.mark.parametrize("space", [
    gym.spaces.Discrete(2, start=1),
    gym.spaces.MultiDiscrete([2, 2]),
    gym.spaces.Box(-np.inf, np.inf, (4,)),
    gym.spaces.Box(-1, 1, (2, 2)),
])
def test_action_space_contract(space):
    with pytest.raises(AssertionError):
        ActionSpace(space)


def test_model_factory_return_contract(monkeypatch):
    space = gym.spaces.Box(-1, 1, (4,))
    spec = model.ModelSpec.from_space("example", space, 2)
    for result in (None, make_policy(space, 3)):
        monkeypatch.setattr(
            model, "import_module",
            lambda _, result=result: SimpleNamespace(make_policy=lambda *_: result),
        )
        with pytest.raises(AssertionError):
            spec.build(space)


def test_model_rejects_wrong_action_value_shape(monkeypatch):
    from dataclasses import replace

    space = gym.spaces.Box(-1, 1, (4,))
    spec = model.ModelSpec.from_space("example", space, 2)
    policy = replace(make_policy(space, 2), decoder=make_policy(space, 3).decoder)
    monkeypatch.setattr(model, "import_module",
                        lambda _: SimpleNamespace(make_policy=lambda *_: policy))
    with pytest.raises(ValueError, match="one value per action"):
        spec.build()


def test_model_rejects_mismatched_observation_space():
    spec = model.ModelSpec.from_space("zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,)), 2)
    with pytest.raises(ValueError, match="observation space"):
        spec.build(gym.spaces.Box(-1, 1, (3,)))


@pytest.mark.parametrize("layer", [
    SumEncoder(((4,),), 8),
    CNNEncoder((8, 8), (4,)),
    DenseDecoder(4, 1, 2, (8,)),
])
def test_bundled_parameters_are_float32_with_x64_enabled(layer):
    previous = jax.config.x64_enabled
    try:
        jax.config.update("jax_enable_x64", True)
        params = layer.init(jax.random.key(7))
    finally:
        jax.config.update("jax_enable_x64", previous)
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(params))

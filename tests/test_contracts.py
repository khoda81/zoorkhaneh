from types import SimpleNamespace

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from zoorkhaneh import model
from zoorkhaneh.collectors.gymnasium import ActionSpace
from zoorkhaneh.engine import replay
from zoorkhaneh.models.layers import CNNEncoder, DenseDecoder
from zoorkhaneh.models.mlp import make_policy


@pytest.mark.parametrize("shape", [(63,), (16,), (65,)])
def test_cnn_shape_contract(shape):
    with pytest.raises(AssertionError):
        _ = CNNEncoder.create(jax.random.key(0), shape, (16, 32, 64))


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
    for result, error, message in (
        (None, TypeError, "Policy"),
        (SimpleNamespace(p=.01, initial_latent=lambda key: jnp.zeros(1),
                         action_values=lambda obs, z: (jnp.zeros(2), jnp.zeros(2))),
         TypeError, "latent"),
        (make_policy(jax.random.key(0), space, 3, p=0.01), ValueError, "one value per action"),
        (make_policy(jax.random.key(0), space, 2, p=0.5), ValueError, "p"),
    ):
        monkeypatch.setattr(
            model,
            "import_module",
            lambda _, result=result: SimpleNamespace(
                make_policy=lambda *_, p: result
            ),
        )
        with pytest.raises(error, match=message):
            spec.build(jax.random.key(0), space, p=0.01)


@pytest.mark.parametrize("p", [-0.01, 1.01, float("nan")])
def test_policy_rejects_invalid_p(p):
    with pytest.raises(AssertionError, match="self.p="):
        make_policy(jax.random.key(0), gym.spaces.Box(-1, 1, (4,)), 2, p=p)


def test_model_rejects_mismatched_observation_space():
    spec = model.ModelSpec.from_space(
        "zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,)), 2
    )
    with pytest.raises(ValueError, match="observation space"):
        spec.build(jax.random.key(0), gym.spaces.Box(-1, 1, (3,)), p=.01)


@pytest.mark.parametrize("layer", [
    lambda key: make_policy(key, gym.spaces.Tuple((gym.spaces.Box(-1, 1, (4,)),)), 2, p=.01),
    lambda key: CNNEncoder.create(key, (8, 8), (4,)),
    lambda key: DenseDecoder.create(key, 5, (8,), 2),
])
def test_bundled_parameters_are_float32_with_x64_enabled(layer):
    previous = jax.config.x64_enabled
    try:
        jax.config.update("jax_enable_x64", True)
        params = layer(jax.random.key(7))
    finally:
        jax.config.update("jax_enable_x64", previous)
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(params))


@pytest.mark.parametrize("hidden", [(), (2, 2)])
def test_dense_decoder_composes_all_layers(hidden):
    decoder = DenseDecoder.create(jax.random.key(42), 2, hidden, 1)
    features = jnp.array([1.0, -2.0])
    expected = features
    if hidden:
        (w1, b1), (w2, b2) = decoder.hidden
        expected = jax.nn.silu(jax.nn.silu(features @ w1 + b1) @ w2 + b2)
    weights, bias = decoder.output
    np.testing.assert_allclose(decoder.decode(features, p=0.1), expected @ weights + bias)

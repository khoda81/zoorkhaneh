import gymnasium as gym
import jax
import jax.numpy as jnp
import pytest
from typeguard import TypeCheckError
from zoorkhaneh.models import carracing, mlp


@pytest.mark.parametrize("factory", [mlp.make_policy, carracing.make_policy])
@pytest.mark.parametrize("space", [
    gym.spaces.MultiDiscrete([2, 3]),
    (1024,),
])
def test_model_factory_rejects_incompatible_space(factory, space):
    with pytest.raises(TypeCheckError, match="observation_space"):
        factory(jax.random.key(0), space, 5, p=.01)


@pytest.mark.parametrize("factory", [mlp.make_policy, carracing.make_policy])
def test_model_factory_checks_num_actions(factory):
    with pytest.raises(TypeCheckError, match="num_actions"):
        factory(jax.random.key(0), gym.spaces.Box(0, 1, (1024,)), 5.0, p=.01)


@pytest.mark.parametrize("factory", [mlp.make_policy, carracing.make_policy])
def test_model_factory_accepts_box(factory):
    policy = factory(jax.random.key(0), gym.spaces.Box(0, 1, (1024,)), 5, p=.01)
    assert policy.action_values(jnp.zeros(1024), jnp.ones(1)).shape == (5,)


def test_structured_space_supported_by_mlp_only():
    space = gym.spaces.Dict({"obs": gym.spaces.Box(-1, 1, (4,))})
    assert mlp.make_policy(jax.random.key(0), space, 5, p=.01).encoder.embed_dim == 64
    with pytest.raises(TypeCheckError, match="observation_space"):
        carracing.make_policy(jax.random.key(0), space, 5, p=.01)


def test_discrete_space_supported_by_mlp_only():
    space = gym.spaces.Discrete(4, start=2)
    assert mlp.make_policy(jax.random.key(0), space, 5, p=.01).encoder.embed_dim == 64
    with pytest.raises(TypeCheckError, match="observation_space"):
        carracing.make_policy(jax.random.key(0), space, 5, p=.01)


def test_mlp_without_latent():
    policy = mlp.make_policy(jax.random.key(0), gym.spaces.Box(-1, 1, (4,)), 2, p=.01, latent_dim=0)
    assert policy.latent_dim == 0
    obs = jnp.ones((8, 4))
    a = policy.sample_batch(obs, jax.random.key(1))
    b = policy.sample_batch(obs, jax.random.key(2))
    assert a.shape == (8,)
    assert jnp.array_equal(a, b)

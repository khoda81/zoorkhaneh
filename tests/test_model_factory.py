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
        factory(space, 5, gamma=.99)


@pytest.mark.parametrize("factory", [mlp.make_policy, carracing.make_policy])
def test_model_factory_checks_num_actions(factory):
    with pytest.raises(TypeCheckError, match="num_actions"):
        factory(gym.spaces.Box(0, 1, (1024,)), 5.0, gamma=.99)


@pytest.mark.parametrize("factory", [mlp.make_policy, carracing.make_policy])
def test_model_factory_accepts_box(factory):
    policy = factory(gym.spaces.Box(0, 1, (1024,)), 5, gamma=.99)
    params = policy.init(jax.random.key(0))
    assert policy.action_values(params, jnp.zeros(1024), jnp.ones(1)).shape == (5,)


def test_structured_space_supported_by_mlp_only():
    space = gym.spaces.Dict({"obs": gym.spaces.Box(-1, 1, (4,))})
    assert mlp.make_policy(space, 5, gamma=.99).encoder.embed_dim == 64
    with pytest.raises(TypeCheckError, match="observation_space"):
        carracing.make_policy(space, 5, gamma=.99)


def test_discrete_space_supported_by_mlp_only():
    space = gym.spaces.Discrete(4, start=2)
    assert mlp.make_policy(space, 5, gamma=.99).encoder.embed_dim == 64
    with pytest.raises(TypeCheckError, match="observation_space"):
        carracing.make_policy(space, 5, gamma=.99)


def test_mlp_without_latent():
    policy = mlp.make_policy(gym.spaces.Box(-1, 1, (4,)), 2, gamma=.99, latent_dim=0)
    params = policy.init(jax.random.key(42))
    assert params.decoder[0][0].shape == (4, 64)
    obs = jnp.ones((8, 4))
    a = policy.sample_batch(params, obs, jax.random.key(1))
    b = policy.sample_batch(params, obs, jax.random.key(2))
    assert a.shape == (8,)
    assert jnp.array_equal(a, b)

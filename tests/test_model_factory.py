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
        factory(jax.random.key(0), space, 5, p=.01, context_size=8)


@pytest.mark.parametrize("factory", [mlp.make_policy, carracing.make_policy])
def test_model_factory_checks_num_actions(factory):
    with pytest.raises(TypeCheckError, match="num_actions"):
        factory(jax.random.key(0), gym.spaces.Box(0, 1, (1024,)), 5.0, p=.01, context_size=8)


@pytest.mark.parametrize("factory", [mlp.make_policy, carracing.make_policy])
def test_model_factory_accepts_box(factory):
    policy = factory(jax.random.key(0), gym.spaces.Box(0, 1, (1024,)), 5, p=.01, context_size=8)
    assert policy.values(jnp.zeros(1024)).shape == (5,)


@pytest.mark.parametrize("space", [
    gym.spaces.Dict({"obs": gym.spaces.Box(-1, 1, (4,))}),
    gym.spaces.Discrete(4, start=2),
])
def test_non_box_space_supported_by_mlp_only(space):
    assert mlp.make_policy(jax.random.key(0), space, 5, p=.01, context_size=8).encoder.embed_dim == 32
    with pytest.raises(TypeCheckError, match="observation_space"):
        carracing.make_policy(jax.random.key(0), space, 5, p=.01, context_size=8)


def test_empty_actor_is_tied_and_collection_uses_independent_keys():
    policy = mlp.make_policy(jax.random.key(0), gym.spaces.Box(-1, 1, (4,)), 2, p=.01, context_size=8)
    obs = jnp.ones((64, 4))
    assert jnp.all(policy.regrets(obs[0]) == 0)
    actions = policy.sample_batch(obs, jax.random.key(1))
    assert actions.shape == (64,)
    assert set(actions.tolist()) == {0, 1}

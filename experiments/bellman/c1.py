"""State attention with scalar corrections. Supply replay via policy.insert."""

from math import prod

import gymnasium as gym
import jax
from zoorkhaneh.algorithms.bellman import BellmanPolicy
from zoorkhaneh.models.layers import Linear, SumEncoder


def make_policy(
    key: jax.Array,
    observation_space: gym.spaces.Box,
    num_actions: int,
    *,
    p: float,
    capacity: int = 256,
    embed_dim: int = 16,
    latent_dim: int = 0,
) -> BellmanPolicy[jax.Array]:
    """A learned Box query. Each insertion initializes its own table rows."""
    spec = jax.ShapeDtypeStruct(observation_space.shape, observation_space.dtype)
    return BellmanPolicy.create(
        SumEncoder((Linear.create(key, prod(spec.shape), embed_dim),)),
        spec,
        num_actions,
        capacity=capacity,
        latent_dim=latent_dim,
        p=p,
    )

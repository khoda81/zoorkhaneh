"""The original two-layer latent MLP."""

import gymnasium as gym
from typeguard import typechecked

from ..algorithms.discrete import DiscretePolicy
from .layers import DenseDecoder, IdentityEncoder


@typechecked
def make_policy(observation_space: gym.spaces.Box, num_actions: int) -> DiscretePolicy:
    return DiscretePolicy.create(
        num_actions, IdentityEncoder(observation_space.shape),
        lambda embed_dim, latent_dim, n: DenseDecoder(embed_dim, latent_dim, n, (64, 64)),
        latent_dim=1,
    )

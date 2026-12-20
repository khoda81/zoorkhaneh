"""The existing CarRacing CNN with a late-fused Gaussian latent."""

import gymnasium as gym
from typeguard import typechecked

from ..algorithms.discrete import DiscretePolicy
from .layers import CNNEncoder, DenseDecoder


@typechecked
def make_policy(observation_space: gym.spaces.Box, num_actions: int) -> DiscretePolicy:
    return DiscretePolicy.create(
        num_actions, CNNEncoder(observation_space.shape, (16, 32, 64)),
        lambda embed_dim, latent_dim, n: DenseDecoder(embed_dim + latent_dim, n, (256, 256)),
        latent_dim=1,
    )

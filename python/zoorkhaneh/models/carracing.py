"""The existing CarRacing CNN with a late-fused Gaussian latent."""

from functools import partial

import gymnasium as gym
from typeguard import typechecked

from ..algorithms.discrete import DiscretePolicy
from .layers import CNNEncoder, DenseDecoder


@typechecked
def make_policy(
    observation_space: gym.spaces.Box, num_actions: int, *, gamma: float
) -> DiscretePolicy:
    return DiscretePolicy.create(
        num_actions,
        CNNEncoder(observation_space.shape, (16, 32, 64)),
        partial(DenseDecoder, (256, 256)),
        gamma=gamma,
        latent_dim=1,
    )

"""Grayscale AIM model with a convolutional encoder."""

import gymnasium as gym
import jax
from typeguard import typechecked

from ..algorithms.aim import AIMPolicy
from .layers import CNNEncoder


@typechecked
def make_policy(
    key: jax.Array,
    observation_space: gym.spaces.Box,
    num_actions: int,
    *,
    p: float,
    context_size: int = 1,
) -> AIMPolicy:
    encoder = CNNEncoder.create(key, observation_space.shape, (16, 32, 64))
    return AIMPolicy.create(
        encoder, num_actions, p=p, context_size=context_size, kernel="spherical"
    )

"""The existing CarRacing CNN with a late-fused Gaussian latent."""

import gymnasium as gym
import jax
from typeguard import typechecked

from ..algorithms.discrete import DiscretePolicy
from .layers import CNNEncoder, DenseDecoder


@typechecked
def make_policy(
    key: jax.Array, observation_space: gym.spaces.Box, num_actions: int, *, p: float
) -> DiscretePolicy[jax.Array]:
    enc_key, dec_key = jax.random.split(key)
    encoder = CNNEncoder.create(enc_key, observation_space.shape, (16, 32, 64))
    decoder = DenseDecoder.create(
        dec_key, encoder.embed_dim + 1, (256, 256), num_actions
    )
    return DiscretePolicy(encoder, decoder, p)

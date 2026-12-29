"""The original two-layer latent MLP."""

from math import prod
from typing import overload

import gymnasium as gym
import jax
from typeguard import typechecked

from ..algorithms.discrete import DiscretePolicy
from ..experience import Observation
from ..model import ObservationTree
from .layers import DenseDecoder, EmbeddingEncoder, IdentityEncoder, Linear, SumEncoder


@overload
def make_policy(
    key: jax.Array,
    observation_space: gym.spaces.Box | gym.spaces.Discrete,
    num_actions: int,
    *,
    p: float,
    latent_dim: int = 1,
) -> DiscretePolicy[jax.Array]: ...


@overload
def make_policy(
    key: jax.Array,
    observation_space: gym.spaces.Dict | gym.spaces.Tuple,
    num_actions: int,
    *,
    p: float,
    latent_dim: int = 1,
) -> DiscretePolicy[Observation[jax.Array]]: ...


@typechecked
def make_policy(
    key: jax.Array,
    observation_space: gym.spaces.Box
    | gym.spaces.Discrete
    | gym.spaces.Dict
    | gym.spaces.Tuple,
    num_actions: int,
    *,
    p: float,
    latent_dim: int = 1,
) -> DiscretePolicy[jax.Array] | DiscretePolicy[Observation[jax.Array]]:
    enc_key, dec_key = jax.random.split(key)
    encoder = make_encoder(enc_key, observation_space)
    decoder = DenseDecoder.create(
        dec_key, encoder.embed_dim + latent_dim, (64, 64), num_actions
    )
    return DiscretePolicy(encoder, decoder, p)


def make_encoder(enc_key, observation_space):
    """Shared Box, categorical and structured observation front end."""
    if isinstance(observation_space, gym.spaces.Box):
        encoder = IdentityEncoder(prod(observation_space.shape))
    elif isinstance(observation_space, gym.spaces.Discrete):
        tree = ObservationTree.from_space(observation_space)
        encoder = EmbeddingEncoder.create(enc_key, tree.n, 64, tree.start)
    else:
        tree = ObservationTree.from_space(observation_space)
        leaves = jax.tree.leaves(tree.map(lambda leaf: leaf))
        encoder = SumEncoder(
            tuple(
                EmbeddingEncoder.create(k, leaf.n, 64, leaf.start)
                if leaf.kind == "discrete"
                else Linear.create(k, prod(leaf.shape), 64)
                for k, leaf in zip(
                    jax.random.split(enc_key, len(leaves)), leaves, strict=True
                )
            )
        )
    return encoder

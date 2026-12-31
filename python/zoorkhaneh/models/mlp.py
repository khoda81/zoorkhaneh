"""AIM residual encoder for vector, categorical and structured observations."""

from math import prod
from typing import NamedTuple

import gymnasium as gym
import jax
from typeguard import typechecked

from ..algorithms.aim import AIMPolicy
from ..model import ObservationTree
from .layers import EmbeddingEncoder, Linear, SumEncoder


class ResidualEncoder(NamedTuple):
    inputs: SumEncoder
    blocks: tuple[Linear, ...]

    @property
    def embed_dim(self):
        return self.inputs.embed_dim

    def encode(self, obs):
        z = self.inputs.encode(obs)
        for layer in self.blocks:
            z = z + layer(jax.nn.relu(z))
        return z


def make_encoder(key, observation_space):
    """Use the same 32-wide, two-block architecture across action counts."""
    tree = ObservationTree.from_space(observation_space)
    leaves = jax.tree.leaves(tree.map(lambda leaf: leaf))
    keys = jax.random.split(key, len(leaves) + 2)
    width = 32
    inputs = SumEncoder(
        tuple(
            EmbeddingEncoder.create(k, leaf.n, width, leaf.start)
            if leaf.kind == "discrete"
            else Linear.create(k, prod(leaf.shape), width)
            for k, leaf in zip(keys[:-2], leaves, strict=True)
        )
    )
    return ResidualEncoder(
        inputs, tuple(Linear.create(k, width, width) for k in keys[-2:])
    )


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
    context_size: int = 1,
) -> AIMPolicy:
    return AIMPolicy.create(
        make_encoder(key, observation_space),
        num_actions,
        p=p,
        context_size=context_size,
        kernel="gaussian",
    )

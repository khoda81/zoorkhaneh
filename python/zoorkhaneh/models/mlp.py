"""The original two-layer latent MLP."""

import gymnasium as gym
import jax
from typeguard import typechecked

from ..algorithms.discrete import DiscretePolicy
from ..model import ObservationTree
from .layers import DenseDecoder, EmbeddingEncoder, IdentityEncoder, SumEncoder


@typechecked
def make_policy(observation_space: gym.spaces.Box | gym.spaces.Discrete | gym.spaces.Dict | gym.spaces.Tuple, num_actions: int, *, latent_dim: int = 1) -> DiscretePolicy:
    if isinstance(observation_space, gym.spaces.Box):
        encoder = IdentityEncoder(observation_space.shape)
    elif isinstance(observation_space, gym.spaces.Discrete):
        tree = ObservationTree.from_space(observation_space)
        encoder = EmbeddingEncoder(tree.n, 64, tree.start)
    else:
        tree = ObservationTree.from_space(observation_space)
        leaves = jax.tree.leaves(tree.map(lambda leaf: leaf))
        encoder = SumEncoder(tuple(x.shape for x in leaves), 64,
                             tuple((x.n, x.start) if x.kind == "discrete" else None
                                   for x in leaves))
    return DiscretePolicy.create(
        num_actions, encoder,
        lambda embed_dim, latent_dim, n: DenseDecoder(embed_dim, latent_dim, n, (64, 64)),
        latent_dim=latent_dim,
    )

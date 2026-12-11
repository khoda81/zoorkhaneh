"""The original two-layer latent MLP."""

import gymnasium as gym
import jax
from typeguard import typechecked

from ..algorithms.discrete import DiscretePolicy
from ..model import ObservationTree
from .layers import DenseDecoder, IdentityEncoder, SumEncoder


@typechecked
def make_policy(observation_space: gym.spaces.Box | gym.spaces.Dict | gym.spaces.Tuple, num_actions: int) -> DiscretePolicy:
    if isinstance(observation_space, gym.spaces.Box):
        encoder = IdentityEncoder(observation_space.shape)
    else:
        spec = ObservationTree.from_space(observation_space).storage_spec()
        encoder = SumEncoder(tuple(x.shape for x in jax.tree.leaves(spec)), 64)
    return DiscretePolicy.create(
        num_actions, encoder,
        lambda embed_dim, latent_dim, n: DenseDecoder(embed_dim, latent_dim, n, (64, 64)),
        latent_dim=1,
    )

"""The original two-layer latent MLP."""

from ..algorithms.discrete import DiscretePolicy
from .layers import DenseDecoder, IdentityEncoder


def make_policy(obs_shape: tuple[int, ...], num_actions: int) -> DiscretePolicy:
    return DiscretePolicy.create(
        num_actions, IdentityEncoder(obs_shape),
        lambda embed_dim, latent_dim, n: DenseDecoder(embed_dim, latent_dim, n, (64, 64)),
        latent_dim=1,
    )

"""The existing CarRacing CNN with a late-fused Gaussian latent."""

from ..algorithms.discrete import DiscretePolicy
from .layers import CNNEncoder, DenseDecoder


def make_policy(obs_shape: tuple[int, ...], num_actions: int) -> DiscretePolicy:
    return DiscretePolicy.create(
        num_actions, CNNEncoder(obs_shape),
        lambda embed_dim, latent_dim, n: DenseDecoder(embed_dim, latent_dim, n, (256, 256)),
        latent_dim=1,
    )

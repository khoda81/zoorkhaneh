"""AIM joint Gaussian action values with a shared low-rank feature map."""

from dataclasses import dataclass, field
from math import sqrt

import gymnasium as gym
import jax
from typeguard import typechecked

from ..algorithms.aim import AIMPolicy, Posterior, Prior
from .layers import DenseDecoder
from .mlp import make_encoder


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class AIMHead:
    network: DenseDecoder
    rank: int = field(metadata={"static": True})

    @property
    def num_actions(self) -> int:
        return self.network.num_actions // (self.rank + 2)

    @property
    def input_dim(self) -> int:
        return self.network.input_dim

    def prior(self, embedding: jax.Array) -> Prior:
        outputs = self.network.decode(embedding, p=0.0).reshape(self.num_actions, -1)
        mean, raw_var = outputs[:, 0], outputs[:, 1]
        return Prior(mean, outputs[:, 2:] / sqrt(self.rank), jax.nn.softplus(raw_var))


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
    rank: int = 32,
) -> AIMPolicy:
    if rank <= 0 or num_actions <= 0 or not 0 <= p <= 1:
        raise ValueError("expected positive rank and action count and p in [0, 1]")
    enc_key, dec_key = jax.random.split(key)
    encoder = make_encoder(enc_key, observation_space)
    network = DenseDecoder.create(
        dec_key, encoder.embed_dim, (64, 64), num_actions * (rank + 2)
    )
    return AIMPolicy(encoder, AIMHead(network, rank), float(p), Posterior.empty(rank))

"""Latent-conditioned discrete action values and full Bellman residuals."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import random

from ..experience import TemporalBatch


class Encoder(Protocol):
    @property
    def embed_dim(self) -> int: ...

    def init(self, rng_key: jax.Array) -> Any: ...
    def apply(self, params: Any, obs: Any) -> jax.Array: ...


class Decoder(Protocol):
    @property
    def input_dim(self) -> int: ...

    def init(self, rng_key: jax.Array) -> Any: ...
    def apply(
        self, params: Any, embedding: jax.Array, latent: jax.Array, *, gamma: float
    ) -> jax.Array: ...


class Parameters(NamedTuple):
    encoder: Any
    decoder: Any


type DecoderFactory = Callable[[int, int], Decoder]


@dataclass(frozen=True)
class DiscretePolicy:
    """Static computation; all trainable state is an explicit parameter pytree.

    The encoder and decoder consume one observation/embedding and latent.
    The learner and collector share the policy definition, never mutable weights.
    """

    encoder: Encoder
    decoder: Decoder
    gamma: float

    def __post_init__(self):
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if self.encoder.embed_dim <= 0 or self.latent_dim < 0:
            raise ValueError("invalid encoder or latent dimension")

    @property
    def latent_dim(self) -> int:
        return self.decoder.input_dim - self.encoder.embed_dim

    @classmethod
    def create(
        cls,
        num_actions: int,
        encoder: Encoder,
        make_decoder: DecoderFactory,
        *,
        gamma: float,
        latent_dim: int = 0,
    ) -> "DiscretePolicy":
        if num_actions <= 0:
            raise ValueError("num_actions must be positive")
        input_dim = encoder.embed_dim + latent_dim
        decoder = make_decoder(input_dim, num_actions)
        if decoder.input_dim != input_dim:
            raise ValueError("decoder must use the requested input dimension")
        return cls(encoder, decoder, gamma)

    def init(self, rng_key: jax.Array) -> Parameters:
        encoder_key, decoder_key = random.split(rng_key)
        return Parameters(
            self.encoder.init(encoder_key), self.decoder.init(decoder_key)
        )

    def action_values(
        self, params: Parameters, obs: Any, latent: jax.Array
    ) -> jax.Array:
        embedding = self.encoder.apply(params.encoder, obs)
        return self.decoder.apply(params.decoder, embedding, latent, gamma=self.gamma)

    def act(self, params: Parameters, obs: Any, latent: jax.Array) -> jax.Array:
        return self.action_values(params, obs, latent).argmax(-1).astype(jnp.int32)

    def sample_latents(
        self, rng_key: jax.Array, batch_shape: tuple[int, ...], dtype
    ) -> jax.Array:
        return random.normal(rng_key, (*batch_shape, self.latent_dim), dtype=dtype)

    def sample(self, params: Parameters, obs: Any, rng_key: jax.Array) -> jax.Array:
        return self.act(params, obs, self.sample_latents(rng_key, (), jnp.float32))

    def sample_batch(
        self, params: Parameters, obs: Any, rng_key: jax.Array
    ) -> jax.Array:
        latents = self.sample_latents(
            rng_key, (jax.tree.leaves(obs)[0].shape[0],), jnp.float32
        )
        return jax.vmap(self.act, in_axes=(None, 0, 0))(params, obs, latents)

    def loss(
        self, params: Parameters, batch: TemporalBatch, rng_key: jax.Array
    ) -> jax.Array:
        # One latent per window; adjacent residuals reuse the same node values.
        latents = self.sample_latents(rng_key, (batch.edge.shape[0],), jnp.float32)

        def window(obs, latent):
            return jax.vmap(self.action_values, in_axes=(None, 0, None))(
                params, obs, latent
            )

        values = jax.vmap(window)(batch.obs, latents)
        valid = batch.valid
        action = jnp.where(valid, batch.act, 0)
        source = jnp.take_along_axis(values[:, :-1], action[..., None], axis=-1)[..., 0]
        target = jnp.where(batch.bootstrap, values[:, 1:].max(-1), 0.0)
        # TODO: Store p = 1 - gamma directly. To retain precision near p = 0,
        # differentiate delta = (v - q) + (r - p * v) without reconstructing gamma.
        residual = jnp.where(valid, batch.reward + self.gamma * target - source, 0.0)
        return jnp.square(residual).sum() / jnp.maximum(valid.sum(), 1)

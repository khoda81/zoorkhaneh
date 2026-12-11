"""Latent-conditioned discrete action values and full Bellman residuals."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import random

from ..experience import TemporalBatch


class Encoder(Protocol):
    embed_dim: int

    def init(self, rng_key: jax.Array) -> Any: ...
    def apply(self, params: Any, obs: Any) -> jax.Array: ...


class Decoder(Protocol):
    def init(self, rng_key: jax.Array) -> Any: ...
    def apply(self, params: Any, embedding: jax.Array, latent: jax.Array) -> jax.Array: ...


class Parameters(NamedTuple):
    encoder: Any
    decoder: Any


type DecoderFactory = Callable[[int, int, int], Decoder]


@dataclass(frozen=True)
class DiscretePolicy:
    """Static computation; all trainable state is an explicit parameter pytree.

    The encoder and decoder consume one observation/embedding and latent.
    The learner and collector share the policy definition, never mutable weights.
    """

    num_actions: int
    encoder: Encoder
    decoder: Decoder
    latent_dim: int

    @classmethod
    def create(
        cls, num_actions: int, encoder: Encoder,
        make_decoder: DecoderFactory, latent_dim: int = 1,
    ) -> "DiscretePolicy":
        assert 0 < num_actions
        assert 0 < encoder.embed_dim
        assert 0 < latent_dim

        return cls(
            num_actions, encoder,
            make_decoder(encoder.embed_dim, latent_dim, num_actions),
            latent_dim,
        )

    def init(self, rng_key: jax.Array) -> Parameters:
        encoder_key, decoder_key = random.split(rng_key)
        return Parameters(self.encoder.init(encoder_key), self.decoder.init(decoder_key))

    def action_values(self, params: Parameters, obs: Any, latent: jax.Array) -> jax.Array:
        embedding = self.encoder.apply(params.encoder, obs)
        return self.decoder.apply(params.decoder, embedding, latent)

    def act(self, params: Parameters, obs: Any, latent: jax.Array) -> jax.Array:
        return self.action_values(params, obs, latent).argmax(-1).astype(jnp.int32)

    def sample_latents(self, rng_key: jax.Array, batch_shape: tuple[int, ...], dtype) -> jax.Array:
        return random.normal(rng_key, (*batch_shape, self.latent_dim), dtype=dtype)

    def sample(self, params: Parameters, obs: Any, rng_key: jax.Array) -> jax.Array:
        return self.act(params, obs, self.sample_latents(rng_key, (), jnp.float32))

    def sample_batch(self, params: Parameters, obs: Any, rng_key: jax.Array) -> jax.Array:
        latents = self.sample_latents(rng_key, (jax.tree.leaves(obs)[0].shape[0],), jnp.float32)
        return jax.vmap(self.act, in_axes=(None, 0, 0))(params, obs, latents)

    def evaluation_latents(self, dtype) -> jax.Array:
        # Preserve the old deterministic approximation for greedy evaluation.
        if self.latent_dim == 0:
            return jnp.empty((1, 0), dtype)
        if self.latent_dim == 1:
            from jax.scipy.special import ndtri

            return ndtri((jnp.arange(16, dtype=dtype) + .5) / 16)[:, None]
        latents = random.normal(random.key(0), (8, self.latent_dim), dtype=dtype)
        return jnp.concatenate((latents, -latents), axis=0)

    def evaluation_action_values(self, params: Parameters, obs: Any) -> jax.Array:
        # Encode once, reuse the embedding across every latent.
        embedding = self.encoder.apply(params.encoder, obs)
        return jax.vmap(self.decoder.apply, in_axes=(None, None, 0))(
            params.decoder, embedding, self.evaluation_latents(jnp.float32)
        )

    def greedy(self, params: Parameters, obs: Any) -> jax.Array:
        return self.evaluation_action_values(params, obs).mean(0).argmax(-1).astype(jnp.int32)

    def residual(
        self, params: Parameters, obs: Any, action: jax.Array,
        reward: jax.Array, bootstrap: jax.Array, next_obs: Any,
        latent: jax.Array, gamma: float,
    ) -> jax.Array:
        action_values, next_action_values = jax.vmap(
            self.action_values, in_axes=(None, 0, None)
        )(params, jax.tree.map(lambda a, b: jnp.stack((a, b)), obs, next_obs), latent)
        return reward + gamma * jnp.where(bootstrap, next_action_values.max(), 0.0) - action_values[action]

    def loss(
        self, params: Parameters, batch: TemporalBatch, rng_key: jax.Array, gamma: float,
    ) -> jax.Array:
        # One latent per window; adjacent residuals reuse the same node values.
        latents = self.sample_latents(rng_key, (batch.edge.shape[0],), jnp.float32)

        def window(obs, latent):
            return jax.vmap(self.action_values, in_axes=(None, 0, None))(params, obs, latent)

        values = jax.vmap(window)(batch.obs, latents)
        valid = batch.valid
        action = jnp.where(valid, batch.act, 0)
        source = jnp.take_along_axis(values[:, :-1], action[..., None], axis=-1)[..., 0]
        target = jnp.where(batch.bootstrap, values[:, 1:].max(-1), 0.0)
        residual = jnp.where(valid, batch.reward + gamma * target - source, 0.0)
        return jnp.mean(jnp.square(residual))

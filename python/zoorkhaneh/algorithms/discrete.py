"""Latent-conditioned discrete action values and full Bellman residuals."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax import random

from ..experience import TemporalBatch


class Encoder[Obs](Protocol):
    @property
    def embed_dim(self) -> int: ...

    def encode(self, obs: Obs, /) -> jax.Array: ...


class ActionHead(Protocol):
    @property
    def input_dim(self) -> int: ...

    @property
    def num_actions(self) -> int: ...


class Decoder(ActionHead, Protocol):
    def decode(self, query: jax.Array, /, *, p: float) -> jax.Array: ...


@runtime_checkable
class Policy[Obs, Latent](Protocol):
    """Inference state belongs to one rollout and can be any JAX pytree."""

    @property
    def p(self) -> float: ...

    def initial_latent(self, key: jax.Array, /) -> Latent: ...

    def action_values(
        self, obs: Obs, latent: Latent, /
    ) -> tuple[jax.Array, Latent]: ...


class GaussianLatent(NamedTuple):
    z: jax.Array
    key: jax.Array


@dataclass(frozen=True)
class GaussianPolicy[Obs, Head: ActionHead](ABC):
    """The two current policies share Gaussian exploration and a window loss."""

    encoder: Encoder[Obs]
    decoder: Head
    p: float = field(metadata={"static": True})

    @property
    def latent_dim(self) -> int:
        return self.decoder.input_dim - self.encoder.embed_dim

    @property
    def num_actions(self) -> int:
        return self.decoder.num_actions

    @abstractmethod
    def values_at(self, obs: Obs, latent: jax.Array) -> jax.Array:
        """Evaluate at a fixed z for training, inspection or pinned playback."""

    def initial_latent(self, key: jax.Array) -> GaussianLatent:
        key, draw = random.split(key)
        return GaussianLatent(self.sample_latents(draw, (), jnp.float32), key)

    def action_values(
        self, obs: Obs, latent: GaussianLatent
    ) -> tuple[jax.Array, GaussianLatent]:
        return self.values_at(obs, latent.z), self.initial_latent(latent.key)

    def act(self, obs: Obs, latent: jax.Array) -> jax.Array:
        return self.values_at(obs, latent).argmax(-1).astype(jnp.int32)

    def sample_latents(
        self, rng_key: jax.Array, batch_shape: tuple[int, ...], dtype
    ) -> jax.Array:
        return random.normal(rng_key, (*batch_shape, self.latent_dim), dtype=dtype)

    def sample_batch(self, obs: Obs, rng_key: jax.Array) -> jax.Array:
        latents = self.sample_latents(
            rng_key, (jax.tree.leaves(obs)[0].shape[0],), jnp.float32
        )
        return jax.vmap(self.act)(obs, latents)

    def loss(self, batch: TemporalBatch[Obs], rng_key: jax.Array) -> jax.Array:
        # One latent per window; adjacent residuals reuse the same node values.
        latents = self.sample_latents(rng_key, (batch.edge.shape[0],), jnp.float32)

        def window(obs, latent):
            return jax.vmap(self.values_at, in_axes=(0, None))(obs, latent)

        values = jax.vmap(window)(batch.obs, latents)
        return residual_loss(values, batch, self.p)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class DiscretePolicy[Obs](GaussianPolicy[Obs, Decoder]):
    """The policy is the trainable pytree. Its discount is static across updates."""

    def __post_init__(self):
        assert 0 <= self.p <= 1, f"{self.p=}"
        assert 0 <= self.encoder.embed_dim, f"{self.encoder.embed_dim=}"
        assert 0 <= self.latent_dim, f"{self.latent_dim=}"
        assert 0 < self.num_actions, f"{self.num_actions=}"

    def tree_flatten(self):
        # Archive metadata serializes endpoint discounts as floats, including 0 and 1.
        return (self.encoder, self.decoder), float(self.p)

    @classmethod
    def tree_unflatten(cls, p, children):
        # JAX also rebuilds trees of placeholders or scalar reductions (e.g.
        # Optax gradient norms). Only the public constructor has model shapes.
        encoder, decoder = children
        policy = object.__new__(cls)
        object.__setattr__(policy, "encoder", encoder)
        object.__setattr__(policy, "decoder", decoder)
        object.__setattr__(policy, "p", p)
        return policy

    def values_at(self, obs: Obs, latent: jax.Array) -> jax.Array:
        assert latent.shape == (self.latent_dim,), (
            f"{latent.shape=}, {self.latent_dim=}"
        )
        query = jnp.concatenate((self.encoder.encode(obs), latent))
        return self.decoder.decode(query, p=self.p)


def residual_loss[Obs](
    values: jax.Array, batch: TemporalBatch[Obs], p: float
) -> jax.Array:
    """Full Bellman residual over the valid edges in a batch of windows."""
    valid = batch.valid
    action = jnp.where(valid, batch.act, 0)
    source = jnp.take_along_axis(values[:, :-1], action[..., None], axis=-1)[..., 0]
    # Keep the small discount correction separate from the value difference.
    v = jnp.where(batch.bootstrap & (p != 1), values[:, 1:].max(-1), 0.0)
    residual = jnp.where(valid, (v - source) + (batch.reward - p * v), 0.0)
    return jnp.square(residual).sum() / jnp.maximum(valid.sum(), 1)

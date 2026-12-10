"""Reusable single-example encoders and decoders for the example models."""

from dataclasses import dataclass
from math import isqrt, prod

import jax
import jax.numpy as jnp
from jax import random


@dataclass(frozen=True)
class IdentityEncoder:
    obs_shape: tuple[int, ...]

    @property
    def embed_dim(self) -> int:
        return prod(self.obs_shape)

    def init(self, rng_key):
        return ()

    def apply(self, params, obs):
        return obs.reshape(-1)


@dataclass(frozen=True)
class CNNEncoder:
    obs_shape: tuple[int, ...]
    channels: tuple[int, ...] = (16, 32, 64)

    @property
    def side(self) -> int:
        side = isqrt(prod(self.obs_shape))
        assert 8 <= side, "CNN requires at least an 8x8 image"
        assert side * side == prod(self.obs_shape), "CNN requires square grayscale observations"
        return side

    @property
    def embed_dim(self) -> int:
        side = self.side
        for _ in self.channels:
            side = (side + 1) // 2
        return side * side * self.channels[-1]

    def init(self, rng_key):
        layers = []
        for key, source, target in zip(
            random.split(rng_key, len(self.channels)), (1, *self.channels), self.channels
        ):
            limit = (6 / (9 * source)) ** .5
            weights = random.uniform(key, (3, 3, source, target), minval=-limit, maxval=limit)
            layers.append((weights, jnp.zeros(target, jnp.float32)))
        return tuple(layers)

    def apply(self, params, obs):
        image = obs.reshape(1, self.side, self.side, 1)
        for weights, bias in params:
            image = jax.nn.silu(jax.lax.conv_general_dilated(
                image, weights, (2, 2), "SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            ) + bias)
        return image.reshape(-1)


@dataclass(frozen=True)
class DenseDecoder:
    embed_dim: int
    latent_dim: int
    num_actions: int
    hidden: tuple[int, ...]

    def init(self, rng_key):
        sizes = (self.embed_dim + self.latent_dim, *self.hidden, self.num_actions)
        layers = []
        for i, (key, source, target) in enumerate(zip(
            random.split(rng_key, len(sizes) - 1), sizes[:-1], sizes[1:]
        )):
            limit = (6 if i < len(sizes) - 2 else 1)**.5 / source**.5
            weights = random.uniform(key, (source, target), minval=-limit, maxval=limit)
            layers.append((weights, jnp.zeros(target, jnp.float32)))
        return tuple(layers)

    def apply(self, params, embedding, latent):
        features = jnp.concatenate((embedding, latent))
        for weights, bias in params[:-1]:
            features = jax.nn.silu(features @ weights + bias)
        weights, bias = params[-1]
        return features @ weights + bias

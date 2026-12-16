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
        return jnp.asarray(obs, jnp.float32).reshape(-1)


@dataclass(frozen=True)
class EmbeddingEncoder:
    n: int
    embed_dim: int
    start: int = 0

    def init(self, rng_key):
        return random.normal(rng_key, (self.n, self.embed_dim), dtype=jnp.float32)

    def apply(self, params, obs):
        # Invalid replay slots contain zero, which need not be a valid category.
        # Clip before subtracting the offset so even masked slots stay finite.
        index = jnp.clip(jnp.asarray(obs, jnp.int32), self.start,
                         self.start + self.n - 1) - self.start
        return params[index]


@dataclass(frozen=True)
class SumEncoder:
    """Independent nonlinear leaf embeddings summed in a common space."""

    shapes: tuple[tuple[int, ...], ...]
    embed_dim: int
    categories: tuple[tuple[int, int] | None, ...] = ()

    def init(self, rng_key):
        params = []
        categories = self.categories or (None,) * len(self.shapes)
        for key, shape, category in zip(random.split(rng_key, len(self.shapes)), self.shapes, categories, strict=True):
            if category is not None:
                n, start = category
                params.append(EmbeddingEncoder(n, self.embed_dim, start).init(key))
                continue
            size = prod(shape)
            limit = (6 / size) ** .5
            weights = random.uniform(key, (size, self.embed_dim), dtype=jnp.float32, minval=-limit, maxval=limit)
            params.append((weights, jnp.zeros(self.embed_dim, jnp.float32)))
        return tuple(params)

    def apply(self, params, obs):
        categories = self.categories or (None,) * len(self.shapes)
        features = []
        for x, p, category in zip(jax.tree.leaves(obs), params, categories, strict=True):
            if category is None:
                w, b = p
                features.append(jax.nn.silu(jnp.asarray(x, jnp.float32).reshape(-1) @ w + b))
            else:
                n, start = category
                features.append(EmbeddingEncoder(n, self.embed_dim, start).apply(p, x))
        return sum(features)


@dataclass(frozen=True)
class CNNEncoder:
    obs_shape: tuple[int, ...]
    channels: tuple[int, ...]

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
            weights = random.uniform(key, (3, 3, source, target), dtype=jnp.float32, minval=-limit, maxval=limit)
            layers.append((weights, jnp.zeros(target, jnp.float32)))
        return tuple(layers)

    def apply(self, params, obs):
        image = jnp.asarray(obs, jnp.float32).reshape(1, self.side, self.side, 1)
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
            weights = random.uniform(key, (source, target), dtype=jnp.float32, minval=-limit, maxval=limit)
            layers.append((weights, jnp.zeros(target, jnp.float32)))
        return tuple(layers)

    def apply(self, params, embedding, latent):
        features = jnp.concatenate((embedding, latent))
        for weights, bias in params[:-1]:
            features = jax.nn.silu(features @ weights + bias)
        weights, bias = params[-1]
        return features @ weights + bias

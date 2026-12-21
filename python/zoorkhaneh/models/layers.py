"""Initialized, single-example encoders and decoders."""

from dataclasses import dataclass, field
from functools import reduce
from math import isqrt, prod
from operator import add
from typing import NamedTuple, Self

import jax
import jax.numpy as jnp
from jax import random

from ..experience import Observation


class Linear(NamedTuple):
    weight: jax.Array
    bias: jax.Array

    @classmethod
    def create(
        cls, key: jax.Array, inputs: int, outputs: int, *, scale: float = 6
    ) -> Self:
        assert 0 <= inputs, f"{inputs=}"
        assert 0 < outputs, f"{outputs=}"
        limit = (scale / inputs) ** 0.5
        weight = random.uniform(
            key, (inputs, outputs), dtype=jnp.float32, minval=-limit, maxval=limit
        )
        return cls(weight, jnp.zeros(outputs, jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x @ self.weight + self.bias


@jax.tree_util.register_static
@dataclass(frozen=True)
class IdentityEncoder:
    embed_dim: int

    def encode(self, obs: jax.Array) -> jax.Array:
        return jnp.asarray(obs, jnp.float32).reshape(-1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class EmbeddingEncoder:
    table: jax.Array
    start: int = field(default=0, metadata={"static": True})

    @classmethod
    def create(cls, key: jax.Array, n: int, embed_dim: int, start: int = 0) -> Self:
        return cls(random.normal(key, (n, embed_dim), dtype=jnp.float32), start)

    @property
    def embed_dim(self) -> int:
        return self.table.shape[1]

    def encode(self, obs: jax.Array) -> jax.Array:
        # Invalid replay slots contain zero, which need not be a valid category.
        # Clip before subtracting the offset so even masked slots stay finite.
        index = (
            jnp.clip(
                jnp.asarray(obs, jnp.int32),
                self.start,
                self.start + self.table.shape[0] - 1,
            )
            - self.start
        )
        return self.table[index]


class SumEncoder(NamedTuple):
    """Independent nonlinear leaf embeddings summed in a common space."""

    layers: tuple[Linear | EmbeddingEncoder, ...]

    @property
    def embed_dim(self) -> int:
        first = self.layers[0]
        return (
            first.embed_dim
            if isinstance(first, EmbeddingEncoder)
            else first.bias.shape[0]
        )

    def encode(self, obs: Observation[jax.Array]) -> jax.Array:
        features = []
        for x, layer in zip(jax.tree.leaves(obs), self.layers, strict=True):
            if isinstance(layer, EmbeddingEncoder):
                features.append(layer.encode(x))
            else:
                features.append(
                    jax.nn.silu(layer(jnp.asarray(x, jnp.float32).reshape(-1)))
                )
        return reduce(add, features)


class Conv(NamedTuple):
    weight: jax.Array
    bias: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CNNEncoder:
    layers: tuple[Conv, ...]
    side: int = field(metadata={"static": True})

    @classmethod
    def create(
        cls, key: jax.Array, obs_shape: tuple[int, ...], channels: tuple[int, ...]
    ) -> Self:
        side = isqrt(prod(obs_shape))
        assert 8 <= side, "CNN requires at least an 8x8 image"
        assert side * side == prod(obs_shape), (
            "CNN requires square grayscale observations"
        )
        assert channels
        layers = []
        for sub, source, target in zip(
            random.split(key, len(channels)), (1, *channels), channels
        ):
            limit = (6 / (9 * source)) ** 0.5
            weight = random.uniform(
                sub,
                (3, 3, source, target),
                dtype=jnp.float32,
                minval=-limit,
                maxval=limit,
            )
            layers.append(Conv(weight, jnp.zeros(target, jnp.float32)))
        return cls(tuple(layers), side)

    @property
    def embed_dim(self) -> int:
        side = self.side
        for _ in self.layers:
            side = (side + 1) // 2
        return side * side * self.layers[-1].bias.shape[0]

    def encode(self, obs: jax.Array) -> jax.Array:
        image = jnp.asarray(obs, jnp.float32).reshape(1, self.side, self.side, 1)
        for layer in self.layers:
            image = jax.nn.silu(
                jax.lax.conv_general_dilated(
                    image,
                    layer.weight,
                    (2, 2),
                    "SAME",
                    dimension_numbers=("NHWC", "HWIO", "NHWC"),
                )
                + layer.bias
            )
        return image.reshape(-1)


class DenseDecoder(NamedTuple):
    hidden: tuple[Linear, ...]
    output: Linear

    @classmethod
    def create(
        cls, key: jax.Array, input_dim: int, hidden: tuple[int, ...], num_actions: int
    ) -> Self:
        *keys, output_key = random.split(key, len(hidden) + 1)
        widths = (input_dim, *hidden)
        layers = tuple(
            Linear.create(k, src, dst) for k, src, dst in zip(keys, widths, hidden)
        )
        return cls(layers, Linear.create(output_key, widths[-1], num_actions, scale=1))

    @property
    def input_dim(self) -> int:
        first = self.hidden[0] if self.hidden else self.output
        return first.weight.shape[0]

    @property
    def num_actions(self) -> int:
        return self.output.bias.shape[0]

    def decode(self, query: jax.Array, *, p: float) -> jax.Array:
        for layer in self.hidden:
            query = jax.nn.silu(layer(query))
        return self.output(query)

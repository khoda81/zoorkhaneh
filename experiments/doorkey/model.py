"""Example standalone model with categorical grid embeddings."""

from math import prod
from typing import NamedTuple, TypedDict

import jax
import jax.numpy as jnp
from jax import random
from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.models.layers import DenseDecoder, EmbeddingEncoder, Linear


class DoorKeyObservation(TypedDict):
    image: jax.Array
    direction: jax.Array
    carrying: jax.Array
    time: jax.Array


class DoorKeyEncoder(NamedTuple):
    tables: tuple[jax.Array, ...]
    grid: Linear
    direction: EmbeddingEncoder
    carrying: EmbeddingEncoder
    time: jax.Array

    @property
    def embed_dim(self) -> int:
        return self.grid.bias.shape[0]

    def encode(self, obs: DoorKeyObservation) -> jax.Array:
        image = jnp.asarray(obs["image"], dtype=jnp.int32)
        # Preserve spatial positions, but treat the three channels as categories.
        obj, color, state = self.tables
        cells = obj[image[..., 0]] + color[image[..., 1]] + state[image[..., 2]]
        return (
            jax.nn.silu(self.grid(cells.reshape(-1)))
            + self.direction.encode(obs["direction"])
            + self.carrying.encode(obs["carrying"])
            + jnp.asarray(obs["time"], jnp.float32) @ self.time
        )


def make_policy(
    key, observation_space, num_actions, *, p: float
) -> DiscretePolicy[DoorKeyObservation]:
    image = observation_space["image"]
    assert len(image.shape) == 3, f"{image.shape=}"
    assert image.shape[-1] == 3, f"{image.shape=}"
    direction = observation_space["direction"]
    carrying = observation_space["carrying"]
    enc_key, dec_key = random.split(key)
    *channels, grid, direction_key, carrying_key, time = random.split(enc_key, 7)
    cell_dim, embed_dim = 8, 64
    tables = tuple(
        random.normal(
            k, (int(image.high[..., i].max()) + 1, cell_dim), dtype=jnp.float32
        )
        for i, k in enumerate(channels)
    )
    encoder = DoorKeyEncoder(
        tables,
        Linear.create(grid, prod(image.shape[:-1]) * cell_dim, embed_dim),
        EmbeddingEncoder.create(
            direction_key, int(direction.n), embed_dim, int(direction.start)
        ),
        EmbeddingEncoder.create(
            carrying_key, int(carrying.n), embed_dim, int(carrying.start)
        ),
        random.uniform(time, (1, embed_dim), minval=-1, maxval=1, dtype=jnp.float32),
    )
    decoder = DenseDecoder.create(dec_key, encoder.embed_dim + 1, (64, 64), num_actions)
    return DiscretePolicy(encoder, decoder, p)

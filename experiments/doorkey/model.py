"""Example standalone model: categorical grid embeddings + existing decoder."""

from dataclasses import dataclass
from functools import partial
from math import prod

import jax
import jax.numpy as jnp
from jax import random
from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.models.layers import DenseDecoder, EmbeddingEncoder


@dataclass(frozen=True)
class DoorKeyEncoder:
    grid_shape: tuple[int, ...]
    cardinalities: tuple[int, ...]
    direction: EmbeddingEncoder
    carrying: EmbeddingEncoder
    cell_dim: int = 8
    embed_dim: int = 64

    def init(self, key):
        k_obj, k_color, k_state, k_grid, k_dir, k_carry, k_time = random.split(key, 7)
        tables = tuple(random.normal(k, (n, self.cell_dim), dtype=jnp.float32)
                       for k, n in zip((k_obj, k_color, k_state), self.cardinalities, strict=True))
        width = prod(self.grid_shape[:-1]) * self.cell_dim
        limit = (6 / width) ** .5
        grid = random.uniform(k_grid, (width, self.embed_dim), minval=-limit, maxval=limit,
                              dtype=jnp.float32)
        time = random.uniform(k_time, (1, self.embed_dim), minval=-1, maxval=1, dtype=jnp.float32)
        return (tables, grid, jnp.zeros(self.embed_dim, jnp.float32),
                self.direction.init(k_dir), self.carrying.init(k_carry), time)

    def apply(self, params, obs):
        tables, grid, bias, direction, carrying, time = params
        image = jnp.asarray(obs["image"], dtype=jnp.int32)
        # Preserve spatial positions, but treat the three channels as categories.
        cells = sum(table[image[..., i]] for i, table in enumerate(tables))
        return (
            jax.nn.silu(cells.reshape(-1) @ grid + bias)
            + self.direction.apply(direction, obs["direction"])
            + self.carrying.apply(carrying, obs["carrying"])
            + jnp.asarray(obs["time"], jnp.float32) @ time
        )


def make_policy(observation_space, num_actions, *, gamma):
    image = observation_space["image"]
    if len(image.shape) != 3 or image.shape[-1] != 3:
        raise ValueError("expected a three-channel symbolic MiniGrid image")
    cardinalities = tuple(int(image.high[..., i].max()) + 1 for i in range(3))
    direction = observation_space["direction"]
    carrying = observation_space["carrying"]
    encoder = DoorKeyEncoder(tuple(image.shape), cardinalities,
                             EmbeddingEncoder(int(direction.n), 64, int(direction.start)),
                             EmbeddingEncoder(int(carrying.n), 64, int(carrying.start)))
    return DiscretePolicy.create(
        num_actions, encoder,
        partial(DenseDecoder, (64, 64)), gamma=gamma, latent_dim=1,
    )

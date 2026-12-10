"""Structural algorithm interfaces. Parameters are arbitrary JAX pytrees."""

from typing import Any, Protocol, runtime_checkable

import jax

from .experience import TemporalBatch


class Algorithm(Protocol):
    def init(self, rng_key: jax.Array) -> Any: ...
    def loss(self, params: Any, batch: TemporalBatch,
             rng_key: jax.Array, gamma: float) -> jax.Array: ...


@runtime_checkable
class DiscreteInference(Protocol):
    num_actions: int

    def sample(self, params: Any, obs: jax.Array, rng_key: jax.Array) -> jax.Array: ...
    def sample_batch(self, params: Any, obs: jax.Array, rng_key: jax.Array) -> jax.Array: ...
    def greedy(self, params: Any, obs: jax.Array) -> jax.Array: ...


@runtime_checkable
class DiscreteAlgorithm(Algorithm, DiscreteInference, Protocol):
    """The existing CLI additionally needs a discrete inference interface."""

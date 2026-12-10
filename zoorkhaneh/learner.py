"""Fused sampling and update chunks. No environment or scheduler dependency."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import lax, random

from . import replay
from .algorithms.discrete import DiscretePolicy, Parameters


class State(NamedTuple):
    params: Parameters
    optimizer: optax.OptState
    key: jax.Array


type Update = Callable[[State, replay.Memory], tuple[State, dict[str, jax.Array]]]


def init(policy: DiscretePolicy, optimizer: optax.GradientTransformation, rng_key: jax.Array) -> State:
    init_key, update_key = random.split(rng_key)
    params = policy.init(init_key)
    return State(params, optimizer.init(params), update_key)


def compile_updates(
    policy: DiscretePolicy, optimizer: optax.GradientTransformation,
    gamma: float, batch_size: int, chunk_size: int, temporal_size: int = 1,
    *, sample=replay.sample,
) -> Update:
    """Keep replay resident; fuse sampling, gradients and optimizer into a scan."""
    def objective(params, batch, rng_key):
        return policy.loss(params, batch, rng_key, gamma)

    def update(state: State, memory: replay.Memory):
        key, batch = sample(memory, state.key, batch_size, temporal_size)
        key, sub = random.split(key)
        loss, grads = jax.value_and_grad(objective)(state.params, batch, sub)
        updates, opt = optimizer.update(grads, state.optimizer, state.params)
        params = optax.apply_updates(state.params, updates)
        return State(params, opt, key), {
            "loss": loss, "grad_norm": optax.global_norm(grads),
            "terminal_fraction": jnp.sum(batch.valid & ~batch.bootstrap) / jnp.maximum(batch.valid.sum(), 1),
            "valid_fraction": jnp.mean(batch.valid),
        }

    @jax.jit
    def run(state: State, memory: replay.Memory):
        state, metrics = lax.scan(
            lambda s, _: update(s, memory), state, None, length=chunk_size
        )
        return state, jax.tree.map(jnp.mean, metrics)

    return run

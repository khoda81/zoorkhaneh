"""Fused sampling and update chunks. No environment or scheduler dependency."""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import lax, random

from . import replay


class State(NamedTuple):
    params: Any
    optimizer: optax.OptState
    key: jax.Array


type Update = Callable[[State, replay.Memory], tuple[State, dict[str, jax.Array]]]


def init(policy, optimizer: optax.GradientTransformation, rng_key: jax.Array) -> State:
    init_key, update_key = random.split(rng_key)
    params = policy.init(init_key)
    return State(params, optimizer.init(params), update_key)


def compile_updates(
    policy, optimizer: optax.GradientTransformation,
    gamma: float, batch_size: int, chunk_size: int, temporal_size: int = 1,
    *, sample=replay.sample,
) -> Update:
    """Keep replay resident; fuse sampling, gradients and optimizer into a scan."""
    def objective(params, batch, rng_key):
        return policy.loss(params, batch, rng_key, gamma)

    @jax.jit
    def optimize(state: State, batch, sub):
        loss, grads = jax.value_and_grad(objective)(state.params, batch, sub)
        updates, opt = optimizer.update(grads, state.optimizer, state.params)
        params = optax.apply_updates(state.params, updates)
        return state._replace(params=params, optimizer=opt), (loss, optax.global_norm(grads))

    def update(state: State, memory: replay.Memory):
        key, batch = sample(memory, state.key, batch_size, temporal_size)
        key, sub = random.split(key)
        state = state._replace(key=key)
        valid_count = batch.valid.sum()

        # Speculate unconditionally to keep the device scan branchless.
        # Empty samples discard the entire optimization state, even if
        # their candidate gradients or parameters are nonfinite.
        candidate, (loss, grad_norm) = optimize(state, batch, sub)
        valid = valid_count > 0

        def select(new, old):
            return jnp.where(valid, new, old)

        state = state._replace(
            params=jax.tree.map(select, candidate.params, state.params),
            optimizer=jax.tree.map(select, candidate.optimizer, state.optimizer),
        )
        loss = jnp.where(valid, loss, 0)
        grad_norm = jnp.where(valid, grad_norm, 0)
        return state, {
            "loss": loss, "grad_norm": grad_norm,
            "terminal_fraction": jnp.sum(batch.valid & ~batch.bootstrap) / jnp.maximum(valid_count, 1),
            "valid_fraction": jnp.mean(batch.valid),
        }

    @jax.jit
    def run(state: State, memory: replay.Memory):
        state, metrics = lax.scan(
            lambda s, _: update(s, memory), state, None, length=chunk_size
        )
        return state, jax.tree.map(jnp.mean, metrics)

    return run

"""Fused sampling and update chunks. No environment or scheduler dependency."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import lax, random

from . import replay, rmrl


class State(NamedTuple):
    params: rmrl.Params
    optimizer: object
    key: jax.Array


def init(model, optimizer, key):
    ki, ku = random.split(key)
    params = rmrl.init(model, ki)
    return State(params, optimizer.init(params), ku)


def compile_updates(model, optimizer, gamma, batch_size, chunk_size, mode, *,
                    detach_value=False, regret_gap="squared"):
    """Keep replay resident, fuse sampling/gradients/optimizer into a scan.

    No donation of learner state: an immutable actor snapshot may still be
    read asynchronously by the publisher. Replay donation is on insertion.
    """
    def objective(params, batch, key):
        return rmrl.loss(model, params, batch, key, gamma, mode,
                         detach_value=detach_value, regret_gap=regret_gap)

    def update(state, memory):
        key, batch = replay.sample(memory, state.key, batch_size)
        key, sub = random.split(key)
        (_, metrics), grads = jax.value_and_grad(objective, has_aux=True)(
            state.params, batch, sub)
        updates, opt = optimizer.update(grads, state.optimizer, state.params)
        params = optax.apply_updates(state.params, updates)
        metrics = dict(metrics, terminal_fraction=jnp.mean(~batch.bootstrap),
                       actor_grad_norm=optax.global_norm(grads.actor),
                       critic_grad_norm=optax.global_norm(grads[1:]))
        return State(params, opt, key), metrics

    @jax.jit
    def run(state, memory):
        state, metrics = lax.scan(lambda s, _: update(s, memory),
                                  state, None, length=chunk_size)
        return state, jax.tree.map(jnp.mean, metrics)

    return run

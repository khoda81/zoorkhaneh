"""Fused sampling and update chunks. No environment or scheduler dependency."""

from collections.abc import Callable
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import optax
from jax import lax, random

from . import replay, rmrl


class State(NamedTuple):
    params: rmrl.Params
    optimizer: optax.OptState
    key: jax.Array


type Update = Callable[[State, replay.Memory], tuple[State, dict[str, jax.Array]]]


def init(
    model: rmrl.Model,
    optimizer: optax.GradientTransformation,
    key: jax.Array,
) -> State:
    ki, ku = random.split(key)
    params = rmrl.init(model, ki)
    return State(params, optimizer.init(params), ku)


def compile_updates(
    model: rmrl.Model,
    optimizer: optax.GradientTransformation,
    gamma: float,
    batch_size: int,
    chunk_size: int,
    mode: str,
    *,
    detach_value: bool = False,
    regret_gap: str = "squared",
) -> Update:
    """Keep replay resident, fuse sampling/gradients/optimizer into a scan.

    No donation of learner state: an immutable actor snapshot may still be
    read asynchronously by the publisher. Replay donation is on insertion.
    """

    def objective(
        params: rmrl.Params,
        batch: replay.Batch,
        key: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        return rmrl.loss(
            model,
            params,
            batch,
            key,
            gamma,
            mode,
            detach_value=detach_value,
            regret_gap=regret_gap,
        )

    def update(
        state: State, memory: replay.Memory
    ) -> tuple[State, dict[str, jax.Array]]:
        key, batch = replay.sample(memory, state.key, batch_size)
        key, sub = random.split(key)
        (_, metrics), grads = jax.value_and_grad(objective, has_aux=True)(
            state.params, batch, sub
        )
        updates, opt = optimizer.update(grads, state.optimizer, state.params)
        params = cast(rmrl.Params, optax.apply_updates(state.params, updates))
        metrics = dict(
            metrics,
            terminal_fraction=jnp.mean(~batch.bootstrap),
            actor_grad_norm=(
                jnp.zeros(()) if model.critic == "latent" else optax.global_norm(grads.actor)
            ),
            critic_grad_norm=optax.global_norm(
                grads.actor if model.critic == "latent" else grads[1:]
            ),
        )
        return State(params, opt, key), metrics

    @jax.jit
    def run(state: State, memory: replay.Memory) -> tuple[State, dict[str, jax.Array]]:
        state, metrics = lax.scan(
            lambda s, _: update(s, memory), state, None, length=chunk_size
        )
        return state, jax.tree.map(jnp.mean, metrics)

    return run

"""Fused sampling and update chunks. No environment or scheduler dependency."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import lax, random

from . import replay


class State[P](NamedTuple):
    policy: P
    optimizer: optax.OptState
    key: jax.Array


type Update = Callable[[State, replay.Memory], tuple[State, dict[str, jax.Array]]]


# TODO: Why do we still have this? Doesn't the policy own it's own training?
def _partition(policy):
    """Policies with dynamic non-trainable state select their differentiable subtree."""
    if hasattr(policy, "partition"):
        return policy.partition()
    return policy, lambda weights: weights


def init_optimizer(optimizer: optax.GradientTransformation, policy):
    weights, _ = _partition(policy)
    return optimizer.init(weights)


def compile_updates(
    optimizer: optax.GradientTransformation,
    batch_size: int,
    chunk_size: int,
    temporal_size: int = 1,
    *,
    sample=replay.sample,
) -> Update:
    """Keep replay resident; fuse sampling, gradients and optimizer into a scan."""

    @jax.jit
    def optimize(state: State, batch, sub):
        weights, bind = _partition(state.policy)
        loss, grads = jax.value_and_grad(lambda w: bind(w).loss(batch, sub))(weights)
        updates, opt = optimizer.update(grads, state.optimizer, weights)
        policy = bind(optax.apply_updates(weights, updates))
        if hasattr(policy, "after_update"):
            policy = policy.after_update(batch)
        return state._replace(policy=policy, optimizer=opt), (
            loss,
            optax.tree.norm(grads),
        )

    def update(state: State, memory: replay.Memory):
        # A joint conditioning set can require stronger sampling guarantees
        # than independent training examples. Explicit replay overrides win.
        sampler = sample
        if sampler is replay.sample:
            sampler = getattr(state.policy, "sample_replay", sample)
        key, batch = sampler(memory, state.key, batch_size, temporal_size)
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
            policy=jax.tree.map(select, candidate.policy, state.policy),
            optimizer=jax.tree.map(select, candidate.optimizer, state.optimizer),
        )
        loss = jnp.where(valid, loss, 0)
        grad_norm = jnp.where(valid, grad_norm, 0)
        return state, {
            "loss": loss,
            "grad_norm": grad_norm,
            "terminal_fraction": jnp.sum(batch.valid & ~batch.bootstrap)
            / jnp.maximum(valid_count, 1),
            "valid_fraction": jnp.mean(batch.valid),
        }

    @jax.jit
    def run(state: State, memory: replay.Memory):
        state, metrics = lax.scan(
            lambda s, _: update(s, memory), state, None, length=chunk_size
        )
        return state, jax.tree.map(jnp.mean, metrics)

    return run

"""One fixed-point fit and one leave-one-out encoder update per replay context."""

from collections.abc import Callable
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import lax

from ..algorithms.aim import leave_one_out, transitions
from . import replay


class State[P](NamedTuple):
    policy: P
    optimizer: optax.OptState
    key: jax.Array


type Update = Callable[[State, replay.Memory], tuple[State, dict[str, jax.Array]]]


def init_optimizer(optimizer: optax.GradientTransformation, policy):
    return optimizer.init(policy.encoder)


def compile_updates(
    optimizer: optax.GradientTransformation,
    batch_size: int,
    chunk_size: int,
    temporal_size: int = 1,
    *,
    sample=replay.sample_context,
) -> Update:
    """Resample each step, publishing a freshly solved context after optimization."""

    def update(state, memory):
        key, batch = sample(memory, state.key, batch_size, temporal_size)
        rows = transitions(batch)
        before = state.policy
        count = jnp.sum(rows.valid)

        def optimize():
            conditioned, _, _ = before.condition(rows)
            labels = lax.stop_gradient(conditioned.evidence.target)

            def objective(encoder):
                keys = jax.vmap(encoder.encode)(rows.source)
                return leave_one_out(
                    keys, rows, labels, before.num_actions, before.kernel
                )

            (loss, action_nll), grads = jax.value_and_grad(objective, has_aux=True)(
                before.encoder
            )
            updates, opt = optimizer.update(grads, state.optimizer, before.encoder)
            encoder = optax.apply_updates(before.encoder, updates)
            # Old keys and targets are invalid once the representation changes.
            policy, residual, steps = replace(before, encoder=encoder).condition(rows)
            return State(policy, opt, key), {
                "loss": loss,
                "action_nll": action_nll,
                "outcome_nll": loss - action_nll,
                "grad_norm": optax.tree.norm(grads),
                "terminal_fraction": jnp.sum(rows.valid & ~rows.bootstrap) / count,
                "valid_fraction": jnp.mean(rows.valid),
                "bellman_residual": residual,
                "policy_iterations": steps.astype(jnp.float32),
            }

        def skip():
            return state._replace(key=key), {
                name: jnp.float32(0)
                for name in (
                    "loss",
                    "action_nll",
                    "outcome_nll",
                    "grad_norm",
                    "terminal_fraction",
                    "valid_fraction",
                    "bellman_residual",
                    "policy_iterations",
                )
            }

        return lax.cond(count > 0, optimize, skip)

    @jax.jit
    def run(state: State, memory: replay.Memory):
        state, metrics = lax.scan(
            lambda s, _: update(s, memory), state, None, length=chunk_size
        )
        return state, jax.tree.map(jnp.mean, metrics)

    return run

"""Single-owner learning engine. No environment, scheduling or persistence I/O."""

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import optax

from . import learner
from .replay_runtime import HeadReplay


@dataclass
class Policy:
    """One policy instance owns its model definition, parameters and space spec."""

    spec: Any
    definition: Any
    params: Any


class OptimizationSnapshot(NamedTuple):
    state: optax.OptState
    key: jax.Array
    updates: int


class PolicySnapshot(NamedTuple):
    spec: Any
    params: Any
    optimization: OptimizationSnapshot | None


class Trainer:
    """Synchronous API; updates dispatch asynchronously to JAX's device.

    One owner serializes calls. Neither collectors nor handlers directly
    mutate this object. Persistence and command scheduling are external.
    """

    def __init__(
        self, policy: Policy, optimizer: optax.GradientTransformation,
        optimizer_state: optax.OptState, replay: HeadReplay,
        key: jax.Array, *, gamma: float, batch_size: int, temporal_size: int = 1, updates: int = 0,
    ):
        self.policy = policy
        self.optimizer = optimizer
        self.optimizer_state = optimizer_state
        self.replay = replay
        self._key = key
        self.gamma = gamma
        self.batch_size = batch_size
        self.temporal_size = temporal_size
        self.updates = updates
        self._compiled = {}

    @property
    def state(self) -> learner.State:
        """Functional device state for compiled updates."""
        return learner.State(self.policy.params, self.optimizer_state, self._key)

    def update(self, count: int):
        """Dispatch exactly count optimizer updates; return their state and metrics."""
        if count <= 0:
            raise ValueError("update count must be positive")
        if not self.replay.size:
            raise ValueError("cannot update with empty replay")
        # Cache by execution shape and current learning settings. Neither
        # mutable policy weights nor the replay handle is captured by JIT.
        signature = (count, self.gamma, self.batch_size, self.temporal_size,
                     id(self.policy.definition), id(self.optimizer), self.replay.sample_from)
        if signature not in self._compiled:
            self._compiled[signature] = learner.compile_updates(
                self.policy.definition, self.optimizer, self.gamma,
                self.batch_size, count, self.temporal_size,
                sample=self.replay.sample_from,
            )
        state, metrics = self._compiled[signature](self.state, self.replay.storage)
        self.policy.params, self.optimizer_state, self._key = state
        self.updates += count
        return state, metrics

    def policy_snapshot(self, include_optimizer: bool = False) -> PolicySnapshot:
        """Immutable arrays from one submitted update boundary; no device wait."""
        optimization = (
            OptimizationSnapshot(self.optimizer_state, self._key, self.updates)
            if include_optimizer else None
        )
        return PolicySnapshot(self.policy.spec, self.policy.params, optimization)

    def restore_policy(self, snapshot: PolicySnapshot) -> None:
        """Restore weights, optionally with optimizer state and PRNG.

        Optimizer-inclusive snapshots require the same optimizer definition;
        its callable and hyperparameters are not serialized by this API.
        """
        if self.policy.spec != snapshot.spec:
            raise ValueError("policy snapshot model mismatch")

        def compatible(current, incoming):
            old, old_tree = jax.tree.flatten(current)
            new, new_tree = jax.tree.flatten(incoming)
            return old_tree == new_tree and all(
                a.shape == b.shape and a.dtype == b.dtype for a, b in zip(old, new)
            )

        if not compatible(self.policy.params, snapshot.params):
            raise ValueError("policy snapshot parameter mismatch")
        device = self._key.device
        params = jax.device_put(snapshot.params, device)
        if snapshot.optimization is None:
            opt = self.optimizer.init(params)
            key = self._key
            self.updates = 0
        else:
            if not compatible(self.optimizer_state, snapshot.optimization.state):
                raise ValueError("policy snapshot optimizer state mismatch")
            opt, key = jax.device_put((snapshot.optimization.state, snapshot.optimization.key), device)
            self.updates = snapshot.optimization.updates
        self.policy.params, self.optimizer_state, self._key = params, opt, key

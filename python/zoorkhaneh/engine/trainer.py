"""Single-owner learning engine. No environment, scheduling or persistence I/O."""

from typing import NamedTuple

import jax
import optax

from . import learner
from .replay_runtime import HeadReplay


class OptimizationSnapshot(NamedTuple):
    state: optax.OptState
    key: jax.Array
    updates: int


class PolicySnapshot[S, P](NamedTuple):
    spec: S
    policy: P
    optimization: OptimizationSnapshot | None


class Trainer[S, P]:
    """Synchronous API; updates dispatch asynchronously to JAX's device.

    One owner serializes calls. Neither collectors nor handlers directly
    mutate this object. Persistence and command scheduling are external.
    """

    def __init__(
        self,
        spec: S,
        state: learner.State[P],
        optimizer: optax.GradientTransformation,
        replay: HeadReplay,
        *,
        batch_size: int,
        temporal_size: int = 1,
        updates: int = 0,
    ):
        if len(state.policy.evidence.target) != batch_size * temporal_size:
            raise ValueError("AIM context size must equal batch_size * temporal_size")
        self.spec = spec
        self.state = state
        self.optimizer = optimizer
        self.replay = replay
        self.batch_size = batch_size
        self.temporal_size = temporal_size
        self.updates = updates
        self._compiled = {}

    def update(self, count: int):
        """Dispatch exactly count optimizer updates; return their state and metrics."""
        if count <= 0:
            raise ValueError("update count must be positive")
        if not self.replay.size:
            raise ValueError("cannot update with empty replay")
        # Cache by execution shape and current learning settings. Neither
        # mutable policy weights nor the replay handle is captured by JIT.
        signature = (
            count,
            self.batch_size,
            self.temporal_size,
            id(self.optimizer),
            self.replay.sample_from,
        )
        if signature not in self._compiled:
            self._compiled[signature] = learner.compile_updates(
                self.optimizer,
                self.batch_size,
                count,
                self.temporal_size,
                sample=self.replay.sample_from,
            )
        state, metrics = self._compiled[signature](self.state, self.replay.storage)
        self.state = state
        self.updates += count
        return state, metrics

    def policy_snapshot(self, include_optimizer: bool = False) -> PolicySnapshot[S, P]:
        """Immutable arrays from one submitted update boundary; no device wait."""
        optimization = (
            OptimizationSnapshot(self.state.optimizer, self.state.key, self.updates)
            if include_optimizer
            else None
        )
        return PolicySnapshot(self.spec, self.state.policy, optimization)

    def restore_policy(self, snapshot: PolicySnapshot[S, P]) -> None:
        """Restore weights, optionally with optimizer state and PRNG.

        Optimizer-inclusive snapshots require the same optimizer definition;
        its callable and hyperparameters are not serialized by this API.
        """
        if self.spec != snapshot.spec:
            raise ValueError("policy snapshot model mismatch")

        def compatible(current, incoming):
            old, old_tree = jax.tree.flatten(current)
            new, new_tree = jax.tree.flatten(incoming)
            return old_tree == new_tree and all(
                a.shape == b.shape and a.dtype == b.dtype for a, b in zip(old, new)
            )

        if not compatible(self.state.policy, snapshot.policy):
            raise ValueError("policy snapshot parameter mismatch")
        device = self.state.key.device
        policy = jax.device_put(snapshot.policy, device)
        if snapshot.optimization is None:
            opt = learner.init_optimizer(self.optimizer, policy)
            key = self.state.key
            self.updates = 0
        else:
            if not compatible(self.state.optimizer, snapshot.optimization.state):
                raise ValueError("policy snapshot optimizer state mismatch")
            opt, key = jax.device_put(
                (snapshot.optimization.state, snapshot.optimization.key), device
            )
            self.updates = snapshot.optimization.updates
        self.state = learner.State(policy, opt, key)

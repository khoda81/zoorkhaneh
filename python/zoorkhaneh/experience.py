"""Shared experience representation, independent of replay allocation."""

from typing import NamedTuple

import jax

EMPTY = 0
TERMINAL = 2
LINKED = 3
LINK_BIT = 2
BOOTSTRAP_BIT = 1


class Batch[A = jax.Array](NamedTuple):
    obs: A
    act: A
    reward: A
    bootstrap: A
    next_obs: A


class Step[A = jax.Array](NamedTuple):
    act: A
    reward: A
    next_obs: A
    terminated: A
    truncated: A
    valid: A


class TemporalBatch[A = jax.Array](NamedTuple):
    """B windows of T edges and T+1 observations."""
    obs: A
    act: A
    cumulative_reward: A
    edge: A

    @property
    def valid(self):
        return (self.edge & LINK_BIT) != 0

    @property
    def bootstrap(self):
        return (self.edge & BOOTSTRAP_BIT) != 0

    @property
    def reward(self):
        return self.cumulative_reward[:, 1:] - self.cumulative_reward[:, :-1]


class Transition[A = jax.Array](NamedTuple):
    """Incoming edge from the stream's preceding observation."""
    action: A
    reward: float
    is_terminal: bool


class Message[A = jax.Array](NamedTuple):
    """A node and its incoming edge; None denotes Unlink."""
    observation: A
    edge: Transition[A] | None = None

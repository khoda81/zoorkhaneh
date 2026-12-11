"""Shared experience representation, independent of replay allocation."""

from typing import Any, NamedTuple

import jax

EMPTY = 0
TERMINAL = 2
LINKED = 3
LINK_BIT = 2
BOOTSTRAP_BIT = 1


class TemporalBatch[A = jax.Array](NamedTuple):
    """B windows of T edges and T+1 observations."""
    obs: Any
    act: A
    reward: A
    edge: A

    @property
    def valid(self):
        return (self.edge & LINK_BIT) != 0

    @property
    def bootstrap(self):
        return (self.edge & BOOTSTRAP_BIT) != 0


class Transition[A = jax.Array](NamedTuple):
    """Incoming edge from the stream's preceding observation."""
    action: A
    reward: float
    is_terminal: bool


class Message[A = jax.Array](NamedTuple):
    """A node and its incoming edge; None denotes Unlink."""
    observation: Any
    edge: Transition[A] | None = None

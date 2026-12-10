"""Bound learner dispatch without waiting on the newest scan."""

from collections import deque
from collections.abc import Iterator
from typing import NamedTuple

import jax


class Scan[State, Metrics](NamedTuple):
    version: int
    state: State
    metrics: Metrics


class ScanPipeline[State, Metrics]:
    """Two scans in flight at most; retire in submission order.

    The caller owns the latest state and replay handles. Only retired scans
    may be used for synchronous metrics or publication.
    """

    def __init__(self) -> None:
        self._pending: deque[Scan[State, Metrics]] = deque()

    def submit(
        self, version: int, state: State, metrics: Metrics
    ) -> Scan[State, Metrics] | None:
        self._pending.append(Scan(version, state, metrics))
        if len(self._pending) == 2:
            return self._retire()
        return None

    def _retire(self) -> Scan[State, Metrics]:
        scan = self._pending.popleft()
        jax.block_until_ready((scan.state, scan.metrics))
        return scan

    def drain(self) -> Iterator[Scan[State, Metrics]]:
        while self._pending:
            yield self._retire()

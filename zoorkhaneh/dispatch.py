"""Bound learner dispatch without waiting on the newest scan."""
from collections import deque
from typing import NamedTuple

import jax


class Scan(NamedTuple):
    version: int
    state: object
    metrics: object


class ScanPipeline:
    """Two scans in flight at most; retire in submission order.

    The caller owns the latest state and replay handles. Only retired scans
    may be used for synchronous metrics or publication.
    """

    def __init__(self):
        self._pending = deque()

    def submit(self, version, state, metrics):
        self._pending.append(Scan(version, state, metrics))
        if len(self._pending) == 2:
            return self._retire()
        return None

    def _retire(self):
        scan = self._pending.popleft()
        jax.block_until_ready((scan.state, scan.metrics))
        return scan

    def drain(self):
        while self._pending:
            yield self._retire()

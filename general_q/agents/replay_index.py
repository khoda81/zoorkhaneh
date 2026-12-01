"""CPU-only trajectory topology and uniform transition sampling."""

import numpy as np


class ReplayIndex:
    """Fixed-capacity, time-major ring with independently advancing lanes.

    A record owns its observation and incoming transition payload. linked[i]
    means i -> (i + lanes) % capacity is a real transition. Reset records
    never acquire an incoming link. Dense/sparse indices make sampling
    independent of the number of occupied records.
    """

    def __init__(self, capacity, lanes=1, seed=None):
        if lanes < 1 or capacity < 2 * lanes or capacity % lanes:
            raise ValueError("capacity must be a multiple of lanes, with at least two records per lane")
        self.capacity = capacity
        self.lanes = lanes
        self.tail = np.full(lanes, -1, dtype=np.int64)
        self.open = np.zeros(lanes, dtype=bool)
        self.linked = np.zeros(capacity, dtype=bool)
        self.dense = np.empty(capacity, dtype=np.int64)
        self.sparse = np.full(capacity, -1, dtype=np.int64)
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def lane_indices(self, lanes=None):
        if lanes is None:
            return np.arange(self.lanes, dtype=np.int64)
        lanes = np.asarray(lanes)
        if lanes.ndim != 1 or lanes.dtype.kind not in "iu":
            raise ValueError("lanes must be a one-dimensional integer array")
        if np.any((lanes < 0) | (lanes >= self.lanes)):
            raise ValueError("lane out of range")
        if len(np.unique(lanes)) != len(lanes):
            raise ValueError("lanes must be unique")
        return lanes.astype(np.int64, copy=False)

    def next_slots(self, lanes):
        tails = self.tail[lanes]
        return np.where(tails < 0, lanes, (tails + self.lanes) % self.capacity)

    def _remove(self, slots):
        slots = slots[self.linked[slots]]
        if not len(slots):
            return
        positions = self.sparse[slots]
        new_size = self.size - len(slots)
        self.linked[slots] = False
        # Fill holes below the new end with surviving entries from the tail.
        holes = positions[positions < new_size]
        tail = self.dense[new_size:self.size]
        moved = tail[self.linked[tail]]
        self.dense[holes] = moved
        self.sparse[moved] = holes
        self.sparse[slots] = -1
        self.size = new_size

    def _add(self, slots):
        positions = np.arange(self.size, self.size + len(slots))
        self.dense[positions] = slots
        self.sparse[slots] = positions
        self.linked[slots] = True
        self.size += len(slots)

    def append(self, lanes, *, initial, closed=False):
        """Advance selected lanes. Inputs must already be on CPU."""
        lanes = self.lane_indices(lanes)
        closed = np.broadcast_to(np.asarray(closed, dtype=bool), lanes.shape)
        if not initial and not np.all(self.open[lanes]):
            raise ValueError("Transition requires an initial or nonterminal predecessor")
        slots = self.next_slots(lanes)
        previous = self.tail[lanes]
        # An overwritten record can only be the oldest record in its lane.
        # Its predecessor is the unlinked tail, so only its outgoing link
        # needs invalidation.
        self._remove(slots)
        if not initial:
            self._add(previous)
        self.tail[lanes] = slots
        self.open[lanes] = True if initial else ~closed
        return slots

    def clear(self):
        self.tail.fill(-1)
        self.open.fill(False)
        self.linked.fill(False)
        self.sparse.fill(-1)
        self.size = 0

    def sample(self, batch_size, *, replace=False):
        """Return source and destination indices, uniformly over valid links."""
        if batch_size < 0:
            raise ValueError("batch_size cannot be negative")
        if replace and batch_size and not self.size:
            raise ValueError("Cannot sample an empty replay")
        count = batch_size if replace else min(batch_size, self.size)
        if not count:
            return np.empty((2, 0), dtype=np.int64)
        positions = self.rng.choice(self.size, count, replace=replace, shuffle=False)
        source = self.dense[positions]
        return np.stack((source, (source + self.lanes) % self.capacity))

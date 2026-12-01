"""CPU-only trajectory topology and uniform transition sampling."""

import numpy as np


class ReplayIndex:
    """Time-major ring, shaped (rows, lanes), with independent lane cursors.

    A record owns its observation and incoming transition payload.
    sparse[row, lane] >= 0 means the edge to the next row exists.
    The dense sampling pool stores NumPy flat indices into this 2D grid.
    """

    def __init__(self, capacity, lanes=1, seed=None):
        if lanes < 1 or capacity < 2 * lanes or capacity % lanes:
            raise ValueError("capacity must be a multiple of lanes, with at least two records per lane")
        self.capacity = capacity
        self.lanes = lanes
        self.rows = capacity // lanes
        self.shape = (self.rows, lanes)
        self.tail = np.full(lanes, -1, dtype=np.int64)
        self.open = np.zeros(lanes, dtype=bool)
        dtype = np.int32 if capacity <= np.iinfo(np.int32).max else np.int64
        self.dense = np.empty(capacity, dtype=dtype)
        self.sparse = np.full(self.shape, -1, dtype=dtype)
        self.size = 0
        self.rng = np.random.default_rng(seed)

    @property
    def linked(self):
        """Derived mask for inspection, not needed in the sampling hot path."""
        return self.sparse >= 0

    def __len__(self):
        return self.size

    def lane_indices(self, lanes=None):
        if lanes is None:
            return np.arange(self.lanes, dtype=np.int64)
        lanes = np.asarray(lanes)
        if lanes.ndim != 1 or (lanes.size and lanes.dtype.kind not in "iu"):
            raise ValueError("lanes must be a one-dimensional integer array")
        if np.any((lanes < 0) | (lanes >= self.lanes)):
            raise ValueError("lane out of range")
        if len(np.unique(lanes)) != len(lanes):
            raise ValueError("lanes must be unique")
        return lanes.astype(np.int64, copy=False)

    def next_rows(self, lanes):
        return (self.tail[lanes] + 1) % self.rows

    def _remove(self, rows, lanes):
        positions = self.sparse[rows, lanes]
        valid = positions >= 0
        positions = positions[valid]
        if not len(positions):
            return
        new_size = self.size - len(positions)
        self.sparse[rows[valid], lanes[valid]] = -1
        holes = positions[positions < new_size]
        tail = self.dense[new_size:self.size]
        coords = np.unravel_index(tail, self.shape)
        moved = tail[self.sparse[coords] >= 0]
        self.dense[holes] = moved
        self.sparse[np.unravel_index(moved, self.shape)] = holes
        self.size = new_size

    def _add(self, rows, lanes):
        positions = np.arange(self.size, self.size + len(lanes))
        self.dense[positions] = np.ravel_multi_index((rows, lanes), self.shape)
        self.sparse[rows, lanes] = positions
        self.size += len(lanes)

    def _advance(self, lanes, rows, *, initial, closed):
        # The overwritten record is the oldest in its lane. Only its
        # outgoing edge can exist; the preceding row is the unlinked tail.
        self._remove(rows, lanes)
        if not initial:
            self._add(self.tail[lanes], lanes)
        self.tail[lanes] = rows
        self.open[lanes] = True if initial else ~closed

    def append(self, lanes=None, *, initial, closed=False):
        """Advance selected lanes and return their new row coordinates."""
        lanes = self.lane_indices(lanes)
        closed = np.broadcast_to(np.asarray(closed, dtype=bool), lanes.shape)
        if not initial and not np.all(self.open[lanes]):
            raise ValueError("Transition requires an initial or nonterminal predecessor")
        rows = self.next_rows(lanes)
        self._advance(lanes, rows, initial=initial, closed=closed)
        return rows

    def clear(self):
        self.tail.fill(-1)
        self.open.fill(False)
        self.sparse.fill(-1)
        self.size = 0

    def sample(self, batch_size, *, replace=False):
        """Return (source_row, destination_row, lane) coordinate arrays."""
        if batch_size < 0:
            raise ValueError("batch_size cannot be negative")
        if replace and batch_size and not self.size:
            raise ValueError("Cannot sample an empty replay")
        count = batch_size if replace else min(batch_size, self.size)
        if not count:
            return np.empty((3, 0), dtype=np.int64)
        positions = self.rng.choice(self.size, count, replace=replace, shuffle=False)
        rows, lanes = np.unravel_index(self.dense[positions], self.shape)
        return np.stack((rows, (rows + 1) % self.rows, lanes))

"""Single-owner replay runtime; device operations remain in replay.py."""

from collections import deque

import jax
import numpy as np

from . import replay


class ReplayRuntime:
    """Synchronous dispatch, with asynchronous JAX device execution.

    Calls must be serialized by the owner. Appends accept host chunks in
    the existing synchronized-stream format. A snapshot owns its buffers,
    so subsequent donated writes cannot invalidate it.
    """

    def __init__(self, storage: replay.Replay, *, mutable: bool = False):
        self._device = storage.storage.obs.device
        self._mutable = mutable
        self._install(storage)

    def _install(self, storage: replay.Replay) -> None:
        i = storage.index
        lanes = int(i.lanes)
        spacing = i.edge.shape[0] // lanes
        cursor = int(i.cursor) % spacing
        # The host only tracks edge counts per synchronized tick, not data.
        # Initialize once, including imported or restored experience.
        counts = ((np.asarray(i.edge).reshape(lanes, spacing) & replay.LINK_BIT)
                  != 0).sum(axis=0)
        order = (cursor + np.arange(1, spacing)) % spacing
        self._history = deque(map(int, counts[order]), maxlen=spacing - 1)
        self._size = sum(self._history)
        if self._size != int(i.size) or counts[cursor] != 0:
            raise ValueError("inconsistent replay topology")
        self._lanes = lanes
        self.storage = replay.as_refs(storage) if self._mutable else storage

    @property
    def size(self) -> int:
        """Exact valid-edge count, available without device synchronization."""
        return self._size

    def append(self, experience: replay.Step[np.ndarray]) -> None:
        if experience.valid.ndim != 2 or experience.valid.shape[1] != self._lanes:
            raise ValueError("expected a time-major chunk for the current replay streams")
        counts = np.count_nonzero(experience.valid, axis=1)
        if len(counts) == 0:
            return
        steps = jax.device_put(experience, self._device)
        if self._mutable:
            replay.append_many_ref(self.storage, steps)
        else:
            self.storage = replay.append_many(self.storage, steps)
        if len(counts) >= self._history.maxlen:
            self._history.clear()
            self._history.extend(map(int, counts[-self._history.maxlen:]))
            self._size = sum(self._history)
        else:
            for count in counts:
                self._size += int(count) - self._history[0]
                self._history.append(int(count))

    # Explicit storage argument keeps mutable handles out of JIT closures.
    sample_from = staticmethod(replay.sample)

    def sample(self, key: jax.Array, batch_size: int, temporal_size: int = 1):
        return self.sample_from(self.storage, key, batch_size, temporal_size)

    def snapshot(self) -> replay.Replay:
        if self._mutable:
            return replay.snapshot_refs(self.storage)
        return jax.tree.map(lambda x: x.copy(), self.storage)

    def restore(self, snapshot: replay.Replay) -> None:
        """Replace contents without changing the configured storage layout."""
        current = jax.tree.leaves(self.storage)
        incoming = jax.tree.leaves(snapshot)
        if len(current) != len(incoming) or any(
            x.shape != y.shape or x.dtype != y.dtype for x, y in zip(current, incoming)
        ) or int(snapshot.index.lanes) != self._lanes:
            raise ValueError("replay snapshot layout mismatch")
        with jax.default_device(self._device):
            owned = jax.tree.map(lambda x: jax.device_put(x, self._device).copy(), snapshot)
            self._install(owned)

    def synchronize(self) -> None:
        if self._mutable:
            jax.block_until_ready(self.storage.index.size[...])
        else:
            jax.block_until_ready(self.storage)

"""Single-owner replay runtime; device operations remain in replay.py."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import jax
import numpy as np

from ..experience import Message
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


@dataclass(frozen=True, slots=True)
class _Head:
    observation: np.ndarray
    position: int
    reward: np.float32


class HeadReplay:
    """One flat device allocation, one owner, one resident head per live stream.

    Stream IDs come from the transport and are never reused. The first
    observation creates a head; a close deletes it. A collision relocates
    the displaced head immediately. There must be one spare cell beyond
    the number of live heads. No device read in the write path.
    """

    def __init__(
        self, storage: replay.FlatReplay, *, seed: int,
        mutable: bool = False,
    ):
        self._device = storage.storage.obs.device
        self._mutable = mutable
        self._rng = np.random.default_rng(seed)
        self._heads: dict[int, _Head] = {}
        self._owners: dict[int, int] = {}
        self._install(storage)

    def _install(self, storage: replay.FlatReplay) -> None:
        self._edges = np.array(storage.edge, dtype=np.uint8, copy=True)
        self._size = int(np.count_nonzero(self._edges & replay.LINK_BIT))
        self._owners.clear()
        self.storage = replay.as_refs(storage) if self._mutable else storage

    @property
    def size(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return len(self._edges)

    def close_stream(self, stream: int) -> None:
        head = self._heads.pop(stream, None)
        if head is not None:
            del self._owners[head.position]
        # A connection may close before sending its first observation.

    def _free_position(self) -> int:
        """Uniformly select a non-head cell, without rejection or cascades."""
        position = int(self._rng.integers(self.capacity - len(self._owners)))
        for occupied in sorted(self._owners):
            if occupied > position:
                break
            position += 1
        return position

    def append(self, messages: Iterable[tuple[int, Message | None]]) -> None:
        """Consume validated, ordered events and dispatch one coalesced patch.

        The caller owns validation and supplies immutable observations and
        correctly typed actions/rewards. A new stream starts with Unlink;
        None closes a stream (distinct from a Message with no incoming edge).
        Violating the input contract is a caller error, not a transactional
        batch rejection. Repeated cell writes collapse to their final value.
        """
        obs_shape = self.storage.storage.obs.shape[1:]
        obs_dtype = self.storage.storage.obs.dtype
        act_shape = self.storage.storage.act.shape[1:]
        act_dtype = self.storage.storage.act.dtype
        nodes = {}
        edges = {}
        zero_action = np.zeros(act_shape, act_dtype)
        capacity = self.capacity

        def edge_at(position, edge, action=zero_action):
            self._size += int(bool(edge & replay.LINK_BIT)) - int(
                bool(self._edges[position] & replay.LINK_BIT))
            self._edges[position] = edge
            edges[position] = (edge, action)

        def overwrite(position, observation, reward):
            # Neither a source nor a live head may be silently overwritten.
            assert position not in self._owners
            edge_at((position - 1) % capacity, replay.EMPTY)
            edge_at(position, replay.EMPTY)
            nodes[position] = (observation, reward)

        def place(stream, observation):
            # Choose before releasing the old position: on displacement the
            # incoming writer's source and destination are both still owned.
            position = self._free_position()
            old = self._heads.get(stream)
            if old is not None:
                del self._owners[old.position]
            head = _Head(observation, position, np.float32(0))
            overwrite(position, observation, head.reward)
            self._heads[stream] = head
            self._owners[position] = stream
            return head

        for stream, message in messages:
            if message is None:
                self.close_stream(stream)
                continue
            observation, transition = message
            head = self._heads.get(stream)
            if head is None:
                if transition is not None:
                    raise ValueError("first message must be Unlink")
                if len(self._heads) >= capacity - 1:
                    raise ValueError("replay needs one spare cell beyond live heads")
                place(stream, observation)
                continue

            if transition is not None:
                with np.errstate(over="ignore"):
                    prefix = np.float32(head.reward + transition.reward)
                if not np.isfinite(prefix):
                    # Rebase a copy of the current source, preserving the
                    # previous chain until ordinary eviction.
                    head = place(stream, head.observation)
                    prefix = np.float32(transition.reward)
            else:
                prefix = np.float32(0)

            src = head.position
            dst = (src + 1) % capacity
            displaced = self._owners.get(dst)
            if displaced is not None:
                place(displaced, self._heads[displaced].observation)
            del self._owners[src]
            overwrite(dst, observation, prefix)
            if transition is not None:
                edge_at(src, replay.TERMINAL if transition.is_terminal else replay.LINKED,
                        transition.action)
            self._heads[stream] = _Head(observation, dst, prefix)
            self._owners[dst] = stream

        if not nodes:
            return

        # Bucket shapes to avoid compiling a new scatter executable for
        # every number of collisions. Padding is dropped by the device.
        def padded(mapping, shape, dtype, field):
            n = 1 << (len(mapping) - 1).bit_length()
            result = np.zeros((n, *shape), dtype)
            for i, value in enumerate(mapping.values()):
                result[i] = value[field]
            return result

        def indices(mapping):
            n = 1 << (len(mapping) - 1).bit_length()
            result = np.full(n, capacity, np.int32)
            result[:len(mapping)] = list(mapping)
            return result

        writes = replay.Patch(
            indices(nodes), padded(nodes, obs_shape, obs_dtype, 0),
            padded(nodes, (), np.float32, 1),
            indices(edges), padded(edges, (), np.uint8, 0),
            padded(edges, act_shape, act_dtype, 1),
        )
        writes = jax.device_put(writes, self._device)
        if self._mutable:
            replay.patch_ref(self.storage, writes)
        else:
            self.storage = replay.patch(self.storage, writes)

    sample_from = staticmethod(replay.sample)

    def sample(self, key: jax.Array, batch_size: int, temporal_size: int = 1):
        return self.sample_from(self.storage, key, batch_size, temporal_size)

    def snapshot(self) -> replay.FlatReplay:
        if self._mutable:
            return replay.snapshot_refs(self.storage)
        return jax.tree.map(lambda x: x.copy(), self.storage)

    def restore(self, snapshot: replay.FlatReplay) -> None:
        current = jax.tree.leaves(self.storage)
        incoming = jax.tree.leaves(snapshot)
        if len(current) != len(incoming) or any(
            x.shape != y.shape or x.dtype != y.dtype for x, y in zip(current, incoming)
        ):
            raise ValueError("replay snapshot layout mismatch")
        with jax.default_device(self._device):
            owned = jax.tree.map(lambda x: jax.device_put(x, self._device).copy(), snapshot)
            # Snapshots contain replay data, not live transport heads. Reinsert
            # their last observations immediately, as disconnected nodes.
            # Like ordinary allocations, this can evict adjacent snapshot edges.
            heads = self._heads
            self._heads = {}
            self._install(owned)
            self.append((stream, Message(head.observation)) for stream, head in heads.items())

    def synchronize(self) -> None:
        if self._mutable:
            jax.block_until_ready(replay.snapshot_refs(self.storage))
        else:
            jax.block_until_ready(self.storage)

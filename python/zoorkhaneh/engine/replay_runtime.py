"""Single-owner replay runtime; device operations remain in replay.py."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import jax
import numpy as np

from ..experience import Message, Transition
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


@dataclass
class _Head:
    observation: np.ndarray | None = None
    position: int | None = None
    reward: np.float32 = np.float32(0)


class HeadReplay:
    """One flat device allocation, arbitrary connection-local streams.

    The single owner serializes writes. A stream ID is only a local handle,
    not a persistent peer identity. A displaced head retains its last node
    on the host until the next message. No device read in the write path.
    """

    def __init__(
        self, storage: replay.FlatReplay, *, seed: int,
        mutable: bool = False,
    ):
        self._device = storage.storage.obs.device
        self._mutable = mutable
        self._rng = np.random.default_rng(seed)
        self._next_stream = 0
        self._heads: dict[int, _Head] = {}
        self._owners: dict[int, int] = {}
        self._install(storage)

    def _install(self, storage: replay.FlatReplay) -> None:
        self._edges = np.array(storage.edge, dtype=np.uint8, copy=True)
        self._size = int(np.count_nonzero(self._edges & replay.LINK_BIT))
        self._owners.clear()
        for head in self._heads.values():
            head.position = None
            head.reward = np.float32(0)
        self.storage = replay.as_refs(storage) if self._mutable else storage

    @property
    def size(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return len(self._edges)

    def open_stream(self) -> int:
        stream = self._next_stream
        self._next_stream += 1
        self._heads[stream] = _Head()
        return stream

    def close_stream(self, stream: int) -> None:
        head = self._heads.pop(stream)
        if head.position is not None:
            del self._owners[head.position]
        # The last node has no outgoing edge. Existing experience survives.

    def append(self, messages: Iterable[tuple[int, Message]]) -> None:
        """Apply messages in arrival order, dispatch one coalesced GPU patch.

        Validate the entire input before mutating host state. Repeated writes
        to a cell collapse to its final value; no ambiguous scatter collisions.
        """
        obs_shape = self.storage.storage.obs.shape[1:]
        obs_dtype = self.storage.storage.obs.dtype
        act_shape = self.storage.storage.act.shape[1:]
        act_dtype = self.storage.storage.act.dtype
        prepared = []
        started = set()
        for stream, message in messages:
            head = self._heads[stream]
            observation = np.array(message.observation, dtype=obs_dtype, copy=True)
            if observation.shape != obs_shape or not np.isfinite(observation).all():
                raise ValueError("invalid observation")
            transition = message.edge
            if transition is not None:
                if head.observation is None and stream not in started:
                    raise ValueError("first message must be Unlink")
                action = np.array(transition.action, copy=True)
                if (action.shape != act_shape or not np.isfinite(action).all()
                        or (np.issubdtype(act_dtype, np.integer)
                            and (not np.issubdtype(action.dtype, np.integer)
                                 or np.any(action < np.iinfo(act_dtype).min)
                                 or np.any(action > np.iinfo(act_dtype).max)))):
                    raise ValueError("invalid action")
                action = action.astype(act_dtype)
                reward = np.float32(transition.reward)
                if not np.isfinite(reward) or not np.isfinite(action).all():
                    raise ValueError("nonfinite transition")
                if not isinstance(transition.is_terminal, (bool, np.bool_)):
                    raise ValueError("is_terminal must be boolean")
                transition = Transition(action, reward, transition.is_terminal)
            prepared.append((stream, observation, transition))
            started.add(stream)
        if not prepared:
            return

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
            other = self._owners.pop(position, None)
            if other is not None:
                self._heads[other].position = None
            # A node contributes to both adjacent transitions, including
            # terminal incoming edges whose reward depends on this prefix.
            edge_at((position - 1) % capacity, replay.EMPTY)
            edge_at(position, replay.EMPTY)
            nodes[position] = (observation, reward)

        def allocate(stream, observation):
            position = int(self._rng.integers(capacity))
            overwrite(position, observation, np.float32(0))
            head = self._heads[stream]
            head.position = position
            head.reward = np.float32(0)
            self._owners[position] = stream
            return position

        for stream, observation, transition in prepared:
            head = self._heads[stream]
            if transition is None and head.position is None:
                allocate(stream, observation)
                head.observation = observation
                continue
            if head.position is None:
                allocate(stream, head.observation)
            src = head.position
            dst = (src + 1) % capacity
            # If float32 prefix accumulation would overflow, relocate and
            # rebase the current source, exactly as for a displaced head.
            if transition is not None:
                with np.errstate(over="ignore"):
                    prefix = np.float32(head.reward + transition.reward)
                if not np.isfinite(prefix):
                    del self._owners[src]
                    src = allocate(stream, head.observation)
                    dst = (src + 1) % capacity
                    prefix = transition.reward
            else:
                prefix = np.float32(0)
            del self._owners[src]
            overwrite(dst, observation, prefix)
            if transition is not None:
                edge_at(src, replay.TERMINAL if transition.is_terminal else replay.LINKED,
                        transition.action)
            head.position = dst
            head.observation = observation
            head.reward = prefix
            self._owners[dst] = stream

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
            self._install(owned)

    def synchronize(self) -> None:
        if self._mutable:
            jax.block_until_ready(replay.snapshot_refs(self.storage))
        else:
            jax.block_until_ready(self.storage)

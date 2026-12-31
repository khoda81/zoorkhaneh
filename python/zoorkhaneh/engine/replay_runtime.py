"""Single-owner replay runtime; device operations remain in replay.py."""

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np

from ..experience import Message
from . import replay

type Events = Iterable[tuple[int, Message[object, object] | None]]


@dataclass(frozen=True, slots=True)
class _Head:
    observation: Any
    position: int


@dataclass(frozen=True, slots=True)
class _StagedPatch:
    writes: replay.Patch
    size_delta: int

    def is_ready(self) -> bool:
        return all(leaf.is_ready() for leaf in jax.tree.leaves(self.writes))


class ReplayWriter:
    """Place multi-stream observations on one ring without owning its device arrays.

    Keep one writer for the life of a stream set. Apply each patch in order.
    Starting a new writer drops open streams, as on checkpoint restore.
    """

    def __init__(self, storage: replay.FlatReplay, *, seed: int, rng_state: dict | None = None):
        self.capacity = storage.edge.shape[0]
        self.observation_spec = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape[1:], x.dtype), storage.storage.obs)
        self.action_spec = jax.ShapeDtypeStruct(storage.storage.act.shape[1:], storage.storage.act.dtype)
        self._rng = np.random.default_rng(seed)
        if rng_state is not None:
            try:
                self._rng.bit_generator.state = rng_state
            except (TypeError, KeyError, ValueError, OverflowError) as exc:
                raise ValueError("invalid replay RNG state") from exc
            if self._rng.bit_generator.state != rng_state:
                raise ValueError("noncanonical replay RNG state")
        self._heads: dict[int, _Head] = {}
        self._owners: dict[int, int] = {}

    @property
    def rng_state(self):
        return self._rng.bit_generator.state

    def close_stream(self, stream: int) -> None:
        head = self._heads.pop(stream, None)
        if head is not None:
            del self._owners[head.position]
        # A connection may close before sending its first observation.

    def _free_position(self) -> int:
        """Uniformly select a non-head cell, without rejection or cascades."""
        position = int(self._rng.integers(self.capacity - len(self._owners)))
        for occupied in sorted(self._owners):
            if position < occupied:
                break
            position += 1
        return position

    def plan(self, messages: Events) -> replay.Patch | None:
        """Advance stream heads and coalesce the final writes for each position.

        The caller owns validation and supplies immutable observations and
        correctly typed actions/rewards. A new stream starts with Unlink;
        None closes a stream (distinct from a Message with no incoming edge).
        Violating the input contract is a caller error, not a transactional
        batch rejection. Repeated cell writes collapse to their final value.
        """
        act_shape = self.action_spec.shape
        act_dtype = self.action_spec.dtype
        nodes = {}
        edges = {}
        zero_action = np.zeros(act_shape, act_dtype)
        capacity = self.capacity

        def edge_at(position, edge, action=zero_action, reward=0.0):
            edges[position] = (edge, action, reward)

        def overwrite(position, observation):
            # Neither a source nor a live head may be silently overwritten.
            assert position not in self._owners
            edge_at((position - 1) % capacity, replay.EMPTY)
            edge_at(position, replay.EMPTY)
            nodes[position] = observation

        def place(stream, observation):
            # Choose before releasing the old position: on displacement the
            # incoming writer's source and destination are both still owned.
            position = self._free_position()
            old = self._heads.get(stream)
            if old is not None:
                del self._owners[old.position]
            head = _Head(observation, position)
            overwrite(position, observation)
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
                if capacity - 1 <= len(self._heads):
                    raise ValueError("replay needs one spare cell beyond live heads")
                place(stream, observation)
                continue

            src = head.position
            dst = (src + 1) % capacity
            displaced = self._owners.get(dst)
            if displaced is not None:
                place(displaced, self._heads[displaced].observation)
            del self._owners[src]
            overwrite(dst, observation)
            if transition is not None:
                edge_at(src, replay.TERMINAL if transition.is_terminal else replay.LINKED,
                        transition.action, transition.reward)
            self._heads[stream] = _Head(observation, dst)
            self._owners[dst] = stream

        if not nodes:
            return None

        # Bucket shapes to avoid compiling a new scatter executable for
        # every number of collisions. Padding is dropped by the device.
        def padded(mapping, shape, dtype, field=None):
            n = 1 << (len(mapping) - 1).bit_length()
            result = np.zeros((n, *shape), dtype)
            for i, value in enumerate(mapping.values()):
                result[i] = value if field is None else value[field]
            return result

        def indices(mapping):
            n = 1 << (len(mapping) - 1).bit_length()
            result = np.full(n, capacity, np.int32)
            result[:len(mapping)] = list(mapping)
            return result

        # One common index array for all leaves, with independently typed payloads.
        def pad_leaf(spec, *values):
            n = 1 << (len(values) - 1).bit_length()
            result = np.zeros((n, *spec.shape), spec.dtype)
            for i, value in enumerate(values):
                result[i] = value
            return result

        observations = jax.tree.map(pad_leaf, self.observation_spec, *nodes.values())
        return replay.Patch(
            indices(nodes), observations,
            indices(edges), padded(edges, (), np.uint8, 0),
            padded(edges, act_shape, act_dtype, 1),
            padded(edges, (), np.float32, 2),
        )


# Only the trainer owns its previous storage exclusively and can donate it.
_patch = jax.jit(replay.patch, donate_argnums=(0,))


class HeadReplay:
    """One lazily allocated device ring, one owner, one resident head per live stream.

    Stream IDs come from the transport and are never reused. The first
    observation creates a head; a close deletes it. A collision relocates
    the displaced head immediately. There must be one spare cell beyond
    the number of live heads. No device read in the write path.
    """

    def __init__(
        self, storage: replay.FlatReplay, *, seed: int,
        mutable: bool = False, rng_state: dict | None = None,
        device: jax.Device | None = None,
    ):
        unallocated = isinstance(storage.edge, jax.ShapeDtypeStruct)
        self._device = device if unallocated else storage.edge.device
        if self._device is None:
            raise ValueError("unallocated replay requires a device")
        self._writer = ReplayWriter(storage, seed=seed, rng_state=rng_state)
        self._mutable = mutable
        self._edges = (np.zeros(storage.edge.shape, dtype=np.uint8) if unallocated
                       else np.array(storage.edge, dtype=np.uint8, copy=True))
        # Head metadata describes the newest planned patch. Only committed
        # patches count as available experience for the learner.
        self._planned_size = int(np.count_nonzero(self._edges & replay.LINK_BIT))
        self._staged: deque[_StagedPatch] = deque()
        self.storage = None if unallocated else (replay.as_refs(storage) if self._mutable else storage)

    @classmethod
    def empty(cls, capacity: int, observation_spec: Any, action_shape: tuple[int, ...] = (),
              action_dtype=np.float32, *, seed: int, device: jax.Device,
              mutable: bool = False, rng_state: dict | None = None):
        """Keep only layout and host topology until the first actual observation."""
        layout = jax.eval_shape(lambda: replay.flat_init(capacity, observation_spec, action_shape, action_dtype))
        return cls(layout, seed=seed, mutable=mutable, rng_state=rng_state, device=device)

    def _initialize(self, observation):
        with jax.default_device(self._device):
            first = jax.device_put(observation, self._device)
            storage = replay.flat_init(self.capacity, self.observation_spec,
                                       self._writer.action_spec.shape, self._writer.action_spec.dtype,
                                       initial_observation=first)
            self.storage = replay.as_refs(storage) if self._mutable else storage

    @property
    def observation_spec(self):
        return self._writer.observation_spec

    @property
    def size(self) -> int:
        return self._planned_size - sum(p.size_delta for p in self._staged)

    @property
    def capacity(self) -> int:
        return len(self._edges)

    @property
    def has_staged(self) -> bool:
        return bool(self._staged)

    @property
    def can_stage(self) -> bool:
        return len(self._staged) < 2

    def append(self, messages: Events) -> None:
        """Eager ingestion for direct engine callers; device dispatch stays asynchronous."""
        self.commit_staged()
        self.stage(messages)
        self.commit_staged()

    def stage(self, messages: Events) -> None:
        """Plan and upload a patch. Only committed edges count toward size."""
        if not self.can_stage:
            raise RuntimeError("replay staging queue is full")
        writes = self._writer.plan(messages)
        if writes is None:
            return
        if self.storage is None:
            self._initialize(jax.tree.map(lambda x: x[0], writes.obs))

        # Sources are unique apart from the out-of-bounds padding index.
        valid = writes.sources < self.capacity
        sources = writes.sources[valid]
        edges = writes.edge[valid]
        delta = int(np.count_nonzero(edges & replay.LINK_BIT)) - int(
            np.count_nonzero(self._edges[sources] & replay.LINK_BIT))
        self._edges[sources] = edges
        self._planned_size += delta
        self._staged.append(_StagedPatch(jax.device_put(writes, self._device), delta))

    def _commit_next(self) -> None:
        writes = self._staged[0].writes
        if self._mutable:
            replay.patch_ref(self.storage, writes)
        else:
            self.storage = _patch(self.storage, writes)
        self._staged.popleft()

    def commit_ready(self) -> bool:
        """Apply ready uploads in FIFO order, never waiting on an unfinished upload."""
        committed = False
        while self._staged and self._staged[0].is_ready():
            self._commit_next()
            committed = True
        return committed

    def commit_staged(self) -> None:
        """Dispatch all staged patches, even if uploads are still in flight."""
        while self._staged:
            self._commit_next()

    sample_from = staticmethod(replay.sample_context)

    def sample(self, key: jax.Array, batch_size: int, temporal_size: int = 1):
        if self.storage is None:
            raise ValueError("cannot sample uninitialized replay")
        return replay.sample(self.storage, key, batch_size, temporal_size)

    def snapshot(self) -> replay.FlatReplay | None:
        if self.storage is None:
            return None
        if self._mutable:
            return replay.snapshot_refs(self.storage)
        return jax.tree.map(lambda x: x.copy(), self.storage)

    def export(self) -> tuple[replay.FlatReplay | None, Mapping[str, Any]]:
        """Include staged writes. Transport stream IDs and open heads die on restart."""
        self.commit_staged()
        return self.snapshot(), self._writer.rng_state

    def synchronize(self) -> None:
        if self.storage is None:
            return
        if self._mutable:
            jax.block_until_ready(replay.snapshot_refs(self.storage))
        else:
            jax.block_until_ready(self.storage)

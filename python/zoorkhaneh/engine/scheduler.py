"""Single-owner learner scheduling; native I/O workers never mutate the trainer."""

import logging
import signal
from dataclasses import dataclass
from math import isfinite
from selectors import EVENT_READ, DefaultSelector
from socket import socketpair
from threading import Condition, Event, Lock, Thread
from time import monotonic_ns
from typing import Any

import jax

from ..observation import ObservationCodec

log = logging.getLogger(__name__)


def stage_experience(replay, frames: list[tuple[int, bytes | None, int, int, float]], codec=None) -> None:
    """Decode ordered TCP events and stage their upload without applying it."""
    import numpy as np

    from zoorkhaneh.experience import Message, Transition

    if codec is None:
        codec = ObservationCodec(replay.observation_spec)
    replay.stage(
        (stream, None if obs is None else
         Message(codec.decode(obs),
                 None if edge == 0 else Transition(np.int32(action), reward, edge == 2)))
        for stream, obs, edge, action, reward in frames
    )


@dataclass(frozen=True, slots=True)
class Report:
    submitted: int
    completed: int
    replay_size: int
    elapsed_micros: int
    metrics: Any


class Latest:
    """One replaceable item, never a queue of historical observations."""
    def __init__(self):
        self._condition = Condition()
        self._value = None
        self._closed = False

    def offer(self, value):
        with self._condition:
            if not self._closed:
                self._value = value
                self._condition.notify()

    def take(self):
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._value is not None)
            value, self._value = self._value, None
            return value

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class PolicyWorker:
    """Serialize only on demand, from immutable completed parameter handles."""
    def __init__(self, io, initial, serialize, wrap_bytes):
        self.io = io
        self._latest = initial
        self._lock = Lock()
        self._stop = Event()
        self._serialize = serialize
        self._wrap_bytes = wrap_bytes
        self._thread = Thread(target=self._run, name="policy", daemon=True)

    def start(self):
        self._thread.start()

    def offer(self, version, params):
        with self._lock:
            self._latest = version, params

    def close(self):
        self._stop.set()
        self._thread.join()

    def _run(self):
        cached_version = None
        cached = None
        while not self._stop.is_set():
            batch = self.io.wait_policy()
            if batch is None:
                continue
            try:
                with self._lock:
                    version, params = self._latest
                if version != cached_version:
                    # All explicit host transfers and serialization happen here,
                    # never on the learner thread. Only one snapshot in flight.
                    for leaf in jax.tree.leaves(params):
                        leaf.copy_to_host_async()
                    cached = self._wrap_bytes(self._serialize(version, params))
                    cached_version = version
                batch.reply(cached)
            except Exception:
                log.exception("policy serialization failed")
                batch.fail()


def telemetry_worker(io, mailbox):
    while (report := mailbox.take()) is not None:
        try:
            loss = None if report.metrics is None else float(report.metrics["loss"])
            io.report_telemetry(report.submitted, report.completed, report.replay_size,
                                report.elapsed_micros,
                                loss if loss is not None and isfinite(loss) else None)
        except Exception:
            log.exception("telemetry delivery failed")


def schedule(trainer, io, config, offer_policy, offer_telemetry, wait, stopping=lambda: False):
    """Dispatch one scan ahead of retirement; sleep only when no work remains.

    Replay ownership stays on this thread. Counts are host-observed, and
    the trainer owns the submitted update count.
    """
    replay = trainer.replay
    in_flight = None
    metrics = None
    last_target = None
    last_counters = None
    started = monotonic_ns()
    codec = None

    while not stopping():
        # Clear the wakeup socket before examining ingress. Any later
        # producer notification remains readable until the next iteration.
        io.clear_wake()
        target = io.target()
        committed = replay.commit_ready()
        frames = io.drain_experience() if replay.can_stage else None
        if frames:
            if codec is None:
                codec = ObservationCodec(replay.observation_spec)
            stage_experience(replay, frames, codec)
            committed |= replay.commit_ready()

        submitted = trainer.updates
        count = min(config.update_chunk, max(0, target - submitted))

        # With no learning work to overlap, flush staged experience instead
        # of polling readiness or leaving the first batch stranded.
        if in_flight is None and (not count or not replay.size):
            if replay.has_staged:
                replay.commit_staged()
                committed = True
            if committed:
                replay.synchronize()

        next_scan = trainer.update(count) if count and replay.size else None
        if in_flight is not None:
            state, metrics = jax.block_until_ready(in_flight)
            offer_policy(submitted, state.policy)
        in_flight = next_scan

        target_changed = target != last_target
        if target_changed:
            io.report_state(target, config.lr, trainer.state.policy.p, trainer.batch_size,
                            trainer.temporal_size, config.optimizer, config.update_chunk,
                            replay.capacity)
            last_target = target
        counters = (trainer.updates, submitted, replay.size)
        if target_changed or counters != last_counters:
            offer_telemetry(Report(*counters, (monotonic_ns() - started) // 1000, metrics))
            last_counters = counters

        # Only an actual empty drain proves that ingress is empty. If staging
        # prevented the drain, loop again after freeing a staging slot.
        # A nonempty drain can also leave more messages queued.
        if in_flight is None and frames is not None and not frames and not replay.has_staged:
            wait()


def run(trainer, io, config, serialize, wrap_bytes):
    policy = PolicyWorker(
        io, (trainer.updates, trainer.state.policy),
        serialize,
        wrap_bytes,
    )
    mailbox = Latest()
    telemetry = Thread(target=telemetry_worker, args=(io, mailbox),
                       name="telemetry", daemon=True)
    policy.start()
    telemetry.start()
    try:
        # SIGINT must not interrupt a replay patch or split a parameter/optimizer
        # update. Wake an idle selector and exit between scheduler iterations.
        reader, writer = socketpair()
        with reader, writer, DefaultSelector() as selector:
            selector.register(io, EVENT_READ)
            selector.register(reader, EVENT_READ)
            stopping = False

            def request_stop(*_):
                nonlocal stopping
                if not stopping:
                    stopping = True
                    writer.send(b"x")

            previous = signal.signal(signal.SIGINT, request_stop)
            try:
                schedule(trainer, io, config, policy.offer, mailbox.offer, selector.select,
                         lambda: stopping)
            finally:
                signal.signal(signal.SIGINT, previous)
    finally:
        mailbox.close()
        policy.close()
        telemetry.join()

"""Single-owner learner scheduling; native I/O workers never mutate the trainer."""

import logging
from dataclasses import dataclass
from math import isfinite
from selectors import EVENT_READ, DefaultSelector
from threading import Condition, Event, Lock, Thread
from time import monotonic_ns
from typing import Any

import jax


def stage_experience(replay, frames: list[tuple[int, bytes | None, int, int, float]]) -> None:
    """Decode ordered TCP events and stage their upload without applying it."""
    import numpy as np

    from zoorkhaneh.experience import Message, Transition

    shape = replay.storage.storage.obs.shape[1:]
    replay.stage(
        (stream, None if obs is None else
         Message(np.frombuffer(obs, dtype="<f4").reshape(shape),
                 None if edge == 0 else Transition(np.int32(action), np.float32(reward), edge == 2)))
        for stream, obs, edge, action, reward in frames
    )


@dataclass(frozen=True, slots=True)
class Scan:
    count: int
    result: Any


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
                logging.exception("policy serialization failed")
                batch.fail()


def telemetry_worker(io, mailbox):
    while (report := mailbox.take()) is not None:
        try:
            loss = None if report.metrics is None else float(report.metrics["loss"])
            io.report_telemetry(report.submitted, report.completed, report.replay_size,
                                report.elapsed_micros,
                                loss if loss is not None and isfinite(loss) else None)
        except Exception:
            logging.exception("telemetry delivery failed")


def schedule(trainer, io, config, offer_policy, offer_telemetry, wait):
    """Dispatch one scan ahead of retirement; sleep only when no work remains.

    Replay ownership stays on this thread. Counts are host-observed, and
    submitted is derived from completed plus the outstanding scan.
    """
    replay = trainer.replay
    completed = 0
    in_flight = None
    metrics = None
    last_target = None
    last_counters = None
    started = monotonic_ns()

    while True:
        # Clear the wakeup socket before examining ingress. Any later
        # producer notification remains readable until the next iteration.
        io.clear_wake()
        target = io.target()
        committed = replay.commit_ready()
        frames = io.drain_experience() if replay.can_stage else []
        if frames:
            stage_experience(replay, frames)
            committed |= replay.commit_ready()

        submitted = completed + (in_flight.count if in_flight is not None else 0)
        count = min(config.update_chunk, max(0, target - submitted))

        # With no learning work to overlap, flush staged experience instead
        # of polling readiness or leaving the first batch stranded.
        if in_flight is None and (not count or not replay.size):
            if replay.has_staged:
                replay.commit_staged()
                committed = True
            if committed:
                replay.synchronize()

        next_scan = Scan(count, trainer.update(count)) if count and replay.size else None
        if in_flight is not None:
            state, metrics = jax.block_until_ready(in_flight.result)
            completed += in_flight.count
            offer_policy(completed, state.params)
        in_flight = next_scan

        target_changed = target != last_target
        if target_changed:
            io.report_state(target, config.lr, trainer.gamma, trainer.batch_size,
                            trainer.temporal_size, config.optimizer, config.update_chunk,
                            replay.capacity)
            last_target = target
        counters = (completed + (in_flight.count if in_flight is not None else 0),
                    completed, replay.size)
        if target_changed or counters != last_counters:
            offer_telemetry(Report(*counters, (monotonic_ns() - started) // 1000, metrics))
            last_counters = counters

        # A nonempty drain can leave more messages queued. A staged upload
        # needs one more iteration if we just retired the final scan.
        if in_flight is None and not frames and not replay.has_staged:
            wait()


def run(trainer, io, config, env_id, wrap_bytes):
    from zoorkhaneh import actor_io
    from zoorkhaneh.collectors.gymnasium import ActorSnapshot

    spec = trainer.policy.spec
    policy = PolicyWorker(
        io, (0, trainer.policy.params),
        lambda version, params: actor_io.dumps(env_id, spec, ActorSnapshot(version, params)),
        wrap_bytes,
    )
    mailbox = Latest()
    telemetry = Thread(target=telemetry_worker, args=(io, mailbox),
                       name="telemetry", daemon=True)
    policy.start()
    telemetry.start()
    try:
        with DefaultSelector() as selector:
            selector.register(io, EVENT_READ)
            schedule(trainer, io, config, policy.offer, mailbox.offer, selector.select)
    finally:
        mailbox.close()
        policy.close()
        telemetry.join()

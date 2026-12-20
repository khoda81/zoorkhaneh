from threading import Event
from types import SimpleNamespace

import pytest
from zoorkhaneh.engine import scheduler


class Idle(Exception):
    pass


def test_scheduler_dispatches_ahead_and_hits_exact_target(monkeypatch):
    trace = []
    reports = []
    policies = []
    replay = SimpleNamespace(
        size=1, capacity=8, can_stage=True, has_staged=False,
        commit_ready=lambda: False,
    )

    class Trainer:
        updates = 0
        policy = SimpleNamespace(definition=SimpleNamespace(gamma=.99))
        batch_size = 8
        temporal_size = 1

        def update(self, count):
            self.updates += count
            trace.append(("dispatch", count))
            return SimpleNamespace(params=len(trace)), {"loss": .1}

    trainer = Trainer()
    trainer.replay = replay
    io = SimpleNamespace(
        clear_wake=lambda: None, target=lambda: 5, drain_experience=list,
        report_state=lambda *args: None,
    )
    config = SimpleNamespace(update_chunk=2, lr=.003, optimizer="adam")

    def block(result):
        trace.append(("retire", result[0].params))
        return result

    def idle():
        raise Idle

    monkeypatch.setattr(scheduler.jax, "block_until_ready", block)
    with pytest.raises(Idle):
        scheduler.schedule(trainer, io, config, lambda *x: policies.append(x), reports.append, idle)
    assert [kind for kind, _ in trace] == ["dispatch", "dispatch", "retire",
                                          "dispatch", "retire", "retire"]
    assert [value for kind, value in trace if kind == "dispatch"] == [2, 2, 1]
    assert [version for version, _ in policies] == [2, 4, 5]
    assert [(r.submitted, r.completed) for r in reports] == [(2, 0), (4, 2), (5, 4), (5, 5)]
    assert all(r.submitted >= r.completed for r in reports)


def test_idle_staged_upload_is_flushed_before_waiting(monkeypatch):
    class Replay:
        size = 0
        capacity = 8
        can_stage = True
        has_staged = True

        def commit_ready(self):
            return False

        def commit_staged(self):
            self.has_staged = False
            self.size = 1

        def synchronize(self):
            pass

    replay = Replay()
    trainer = SimpleNamespace(
        replay=replay, updates=0, batch_size=8, temporal_size=1,
        policy=SimpleNamespace(definition=SimpleNamespace(gamma=.99)),
    )
    io = SimpleNamespace(clear_wake=lambda: None, target=lambda: 0,
                         drain_experience=list, report_state=lambda *args: None)
    config = SimpleNamespace(update_chunk=2, lr=.003, optimizer="adam")
    reports = []

    def idle():
        assert not replay.has_staged and replay.size == 1
        raise Idle

    with pytest.raises(Idle):
        scheduler.schedule(trainer, io, config, lambda *_: None, reports.append, idle)
    assert reports[-1].replay_size == 1


def test_idle_does_not_sleep_after_skipping_ingress(monkeypatch):
    replay = SimpleNamespace(
        size=1, capacity=8, can_stage=False, has_staged=True,
        commit_ready=lambda: False, synchronize=lambda: None,
        observation_spec=None,
    )
    pending = [(1, b"obs", 0, 0, 0.)]
    received = []

    def flush():
        replay.has_staged = False
        replay.can_stage = True

    def drain():
        frames = pending.copy()
        pending.clear()
        return frames

    replay.commit_staged = flush
    monkeypatch.setattr(scheduler, "ObservationCodec", lambda _: None)
    monkeypatch.setattr(scheduler, "stage_experience", lambda _, frames, codec: received.extend(frames))
    trainer = SimpleNamespace(
        replay=replay, updates=0, batch_size=8, temporal_size=1,
        policy=SimpleNamespace(definition=SimpleNamespace(gamma=.99)),
    )
    io = SimpleNamespace(clear_wake=lambda: None, target=lambda: 0,
                         drain_experience=drain, report_state=lambda *args: None)
    config = SimpleNamespace(update_chunk=2, lr=.003, optimizer="adam")

    def idle():
        assert not pending
        assert received == [(1, b"obs", 0, 0, 0.)]
        raise Idle

    with pytest.raises(Idle):
        scheduler.schedule(trainer, io, config, lambda *_: None, lambda _: None, idle)


def test_latest_mailbox_replaces_without_waiting():
    mailbox = scheduler.Latest()
    mailbox.offer(1)
    mailbox.offer(2)
    assert mailbox.take() == 2
    mailbox.close()
    assert mailbox.take() is None


def test_telemetry_worker_uses_original_observation_time():
    reports = []
    mailbox = scheduler.Latest()
    io = SimpleNamespace(report_telemetry=lambda *args: reports.append(args))
    mailbox.offer(scheduler.Report(64, 32, 20, 123456, {"loss": .25}))
    mailbox.close()
    scheduler.telemetry_worker(io, mailbox)
    assert reports == [(64, 32, 20, 123456, .25)]


def test_policy_worker_does_not_hold_snapshot_lock_during_serialization():
    import queue
    from threading import get_ident

    requests = queue.Queue()
    entered, release, replied = Event(), Event(), Event()
    calls = []
    replies = []
    main = get_ident()

    class Batch:
        def reply(self, data):
            replies.append(data)
            replied.set()

        def fail(self):
            replied.set()

    def wait():
        try:
            return requests.get(timeout=.01)
        except queue.Empty:
            return None

    def serialize(version, params):
        calls.append((version, get_ident()))
        entered.set()
        assert release.wait(5)
        return str(version).encode()

    # Empty parameter pytree is sufficient for the mailbox/worker test.
    worker = scheduler.PolicyWorker(SimpleNamespace(wait_policy=wait),
                                    (0, {}), serialize, lambda x: x)
    worker.start()
    try:
        requests.put(Batch())
        assert entered.wait(5)
        # Publication must return while serialization of the prior version is blocked.
        worker.offer(1, {})
        release.set()
        assert replied.wait(5)
        replied.clear()
        requests.put(Batch())
        assert replied.wait(5)
        replied.clear()
        requests.put(Batch())
        assert replied.wait(5)
        assert replies == [b"0", b"1", b"1"]
        assert [version for version, _ in calls] == [0, 1]
        assert all(thread != main for _, thread in calls)
    finally:
        release.set()
        worker.close()

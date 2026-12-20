from threading import Event
from time import monotonic, sleep

import numpy as np
from zoorkhaneh.collectors.player import RecordedStep, Recorder, Recording


def step(index, *, terminated=False, truncated=False):
    return RecordedStep(1, index, np.array([index], np.float32),
                        np.array([index + 1], np.float32), 0, 1., terminated, truncated)


def test_recording_modes():
    assert not Recording.OFF.includes(False) and not Recording.OFF.includes(True)
    assert Recording.ALL.includes(False) and Recording.ALL.includes(True)
    assert not Recording.OVERRIDES.includes(False) and Recording.OVERRIDES.includes(True)


def test_linkage_breaks_only_on_skipped_step_or_episode_boundary():
    first = step(0)
    assert [m.edge is None for m in first.messages(None)] == [True, False]
    # Pausing does not change the simulation index.
    assert [m.edge is None for m in step(1).messages(first.link)] == [False]
    assert [m.edge is None for m in step(3).messages(first.link)] == [True, False]
    terminal = step(1, terminated=True)
    assert list(terminal.messages(first.link))[-1].edge.is_terminal
    assert [m.edge is None for m in step(2).messages(terminal.link)] == [True, False]
    truncated = step(1, truncated=True)
    assert not list(truncated.messages(first.link))[-1].edge.is_terminal
    assert truncated.link is None


def test_worker_recovers_linkage_after_skipped_steps():
    messages = []
    delivered = Event()

    class Stream:
        def send(self, message):
            messages.append(message)
            if len(messages) == 5:
                delivered.set()

        def close(self):
            pass

    recorder = Recorder(Stream, 4)
    try:
        for i in (0, 1, 4):
            assert recorder.offer(step(i))
        assert delivered.wait(3)
        assert [m.edge is None for m in messages] == [True, False, False, True, False]
        assert [m.observation.item() for m in messages] == [0, 1, 2, 4, 5]
    finally:
        recorder.close()


def test_queue_overflow_does_not_block_or_link_across_drop():
    started, release, delivered = Event(), Event(), Event()
    messages = []

    class Stream:
        def send(self, message):
            messages.append(message)
            if len(messages) == 1:
                started.set()
                assert release.wait(3)
            if len(messages) == 5:
                delivered.set()

        def close(self):
            pass

    recorder = Recorder(Stream, 8 * 1024**2)  # one queued item
    try:
        assert recorder.offer(step(0))
        assert started.wait(3)
        assert recorder.offer(step(1))
        assert not recorder.offer(step(2))
        release.set()
        deadline = monotonic() + 3
        while len(messages) < 3 and monotonic() < deadline:
            sleep(.001)
        assert len(messages) == 3
        assert recorder.offer(step(3))
        assert delivered.wait(3)
        assert [m.edge is None for m in messages] == [True, False, False, True, False]
        assert recorder.dropped == 1
    finally:
        release.set()
        recorder.close()


def test_worker_reports_delivery_failure(caplog):
    def connect():
        raise ConnectionRefusedError("test recorder refusal")

    recorder = Recorder(connect, 4)
    try:
        assert recorder.offer(step(0))
    finally:
        recorder.close()
    assert recorder.failed == 1
    assert "test recorder refusal" in caplog.text
    assert any(record.exc_info for record in caplog.records)


def test_policy_file_cache_retains_failure_until_compatible_refresh(tmp_path):
    from types import SimpleNamespace

    from scripts.play import PolicySource
    from zoorkhaneh.actor_io import ActorFile

    valid_source = True

    def verify_source():
        if not valid_source:
            raise ValueError("model source changed")

    model = SimpleNamespace(verify_source=verify_source)

    def policy(version, p):
        return ActorFile("CartPole-v1", model, SimpleNamespace(version=version, actor=SimpleNamespace(p=p)))

    initial = policy(1, .01)
    incompatible = policy(2, .5)
    recovered = policy(3, .01)
    path = tmp_path / "actor.npz"
    path.write_text("first")
    snapshots = {"first": initial, "incompatible": incompatible, "recovered": recovered}
    loads = []

    def load():
        name = path.read_text()
        loads.append(name)
        return snapshots[name]

    source = PolicySource(load, initial, path=path)
    try:
        assert source.request().result() == (initial, None)
        assert source.request().result() == (initial, None)
        assert loads == ["first"]

        path.write_text("incompatible")
        for _ in range(2):
            current, error = source.request().result()
            assert current is initial
            assert "discount changed" in error
        assert loads == ["first", "incompatible", "incompatible"]

        path.write_text("recovered")
        assert source.request().result() == (recovered, None)
        valid_source = False
        current, error = source.request().result()
        assert current is recovered
        assert "model source changed" in error
        valid_source = True
        assert source.request().result() == (recovered, None)
        assert loads[-1] == "recovered"
    finally:
        source.close()

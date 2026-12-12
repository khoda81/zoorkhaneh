from threading import Event
from time import monotonic, sleep

import numpy as np
from zoorkhaneh.collectors.player import Input, RecordedStep, Recorder, Recording


def step(index, *, terminated=False, truncated=False):
    return RecordedStep(1, index, np.array([index], np.float32),
                        np.array([index + 1], np.float32), 0, 1., terminated, truncated)


def test_actor_tap_and_hold_while_paused():
    inputs = Input({frozenset('a'): 0}, paused=True)
    assert inputs.step() == (False, None)
    inputs.key_down('return')
    inputs.key_up('return')
    assert inputs.step() == (True, None)
    assert inputs.step() == (False, None)
    inputs.key_down('return')
    for _ in range(3):
        assert inputs.step() == (True, None)
    inputs.key_up('return')
    assert inputs.step() == (False, None)


def test_human_override_has_priority_while_enter_is_held():
    inputs = Input({frozenset('a'): 0, frozenset('ad'): 2}, paused=True)
    inputs.key_down('return')
    assert inputs.step() == (True, None)
    inputs.key_down('a')
    assert inputs.step() == (True, 0)
    assert inputs.step() == (True, 0)
    inputs.key_down('d')
    assert inputs.step() == (True, 2)
    assert inputs.step() == (True, 2)
    inputs.key_up('d')
    assert inputs.step() == (True, 0)
    inputs.key_up('a')
    assert inputs.step() == (True, None)
    inputs.key_down('a')
    assert inputs.step() == (True, 0)
    inputs.key_up('return')
    assert inputs.step() == (False, None)
    # An already-held action overrides a new Enter tap as well.
    inputs.key_down('return')
    inputs.key_up('return')
    assert inputs.step() == (True, 0)
    assert inputs.step() == (False, None)


def test_manual_action_zero_and_paused_step_only_on_press():
    inputs = Input({frozenset('a'): 0, frozenset('ad'): 2}, paused=True)
    inputs.key_down('a')
    assert inputs.step() == (True, 0)
    inputs.key_down('a')  # repeated keydown is ignored
    assert inputs.step() == (False, None)
    inputs.key_down('d')
    assert inputs.step() == (True, 2)
    assert inputs.step() == (False, None)
    inputs.paused = False
    assert inputs.step() == (True, 2)
    inputs.clear()
    assert inputs.step() == (True, None)


def test_modes_are_exclusive():
    mode = Recording.OFF.toggle(Recording.ALL)
    assert mode.includes(False) and mode.includes(True)
    mode = mode.toggle(Recording.OVERRIDES)
    assert mode.includes(True) and not mode.includes(False)
    assert mode.toggle(Recording.OVERRIDES) == Recording.OFF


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

"""Input and ordered experience delivery for the interactive player."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import numpy as np

from ..experience import Message, Transition


class Recording(StrEnum):
    OFF = "off"
    ALL = "all"
    OVERRIDES = "overrides"

    def toggle(self, mode):
        return Recording.OFF if self == mode else mode

    def includes(self, override: bool) -> bool:
        return self == Recording.ALL or (self == Recording.OVERRIDES and override)


def override_action(mapping, held):
    """Prefer the most specific matching chord; ties use mapping order."""
    match = max((keys for keys in mapping if keys <= held), key=len, default=None)
    return None if match is None else mapping[match]


class Input:
    """All state belongs to the window thread. No OS key repeat required."""
    def __init__(self, mapping, paused=False):
        self.mapping = mapping
        self.paused = paused
        self.held = set()
        self.manual_tap = None
        self.actor_tap = False

    def key_down(self, key):
        if key in self.held:
            return
        self.held.add(key)
        if key == "return":
            self.actor_tap = True
        elif any(key in chord for chord in self.mapping):
            action = override_action(self.mapping, self.held)
            if action is not None:
                self.manual_tap = action

    def key_up(self, key):
        self.held.discard(key)

    def clear(self):
        self.held.clear()
        self.manual_tap = None
        self.actor_tap = False

    def step(self):
        """Return (advance, override). None means actor, not a noop action."""
        tap, self.manual_tap = self.manual_tap, None
        actor_tap, self.actor_tap = self.actor_tap, False
        if self.paused:
            if tap is not None:
                return True, tap
            if actor_tap or "return" in self.held:
                return True, override_action(self.mapping, self.held)
            return False, None
        action = override_action(self.mapping, self.held)
        return True, action if action is not None else tap


@dataclass(frozen=True, slots=True)
class RecordedStep:
    index: int
    observation: np.ndarray
    next_observation: np.ndarray
    action: int
    reward: float
    terminated: bool
    truncated: bool

    def messages(self, previous_index):
        """A missing step or reset breaks linkage, not the pause toggle itself."""
        if previous_index != self.index - 1:
            yield Message(self.observation)
        yield Message(self.next_observation, Transition(self.action, self.reward, self.terminated))

    @property
    def link(self):
        return None if self.terminated or self.truncated else self.index


class Recorder:
    """Bounded, nonblocking producer; only the worker owns the TCP stream.

    Each queued item contains both observations, so the worker can recover
    linkage independently after overflow, skipped steps, or connection failure.
    """
    def __init__(self, connect: Callable, observation_bytes: int):
        self._connect = connect
        self._queue = Queue(maxsize=max(1, min(256, (8 * 1024**2) // (2 * observation_bytes + 32))))
        self._stop = Event()
        self._thread = Thread(target=self._run, name="experience", daemon=True)
        self.dropped = 0  # producer-owned overflow count
        self.failed = 0   # worker-owned delivery failure count
        self.status = "idle"
        self._thread.start()

    def offer(self, step):
        try:
            self._queue.put_nowait(step)
        except Full:
            self.dropped += 1
            return False
        return True

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)
        if self._thread.is_alive():
            print("experience worker did not finish before shutdown", flush=True)

    def _run(self):
        stream = None
        previous_index = None
        retry_at = 0.0
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    step = self._queue.get(timeout=.1)
                except Empty:
                    continue
                if monotonic() < retry_at:
                    self.failed += 1
                    continue
                try:
                    if stream is None:
                        self.status = "connecting"
                        stream = self._connect()
                        previous_index = None
                    for message in step.messages(previous_index):
                        stream.send(message)
                    previous_index = step.link
                    self.status = "connected"
                except (OSError, ValueError) as exc:
                    self.failed += 1
                    self.status = f"error: {exc}"
                    if stream is not None:
                        stream.close()
                    stream = None
                    previous_index = None
                    retry_at = monotonic() + 1
        finally:
            if stream is not None:
                stream.close()

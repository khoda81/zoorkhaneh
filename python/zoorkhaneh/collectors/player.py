"""Ordered experience delivery for the interactive player."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from typing import Any

from ..experience import Message, Transition


class Recording(StrEnum):
    # NOTE: Fine for now, but later we should store this as a boolean per transition group. For now we have two groups:
    # NOTE: 1. Human overrides
    # NOTE: 2. Agent defaults
    # NOTE: And our 3 modes are: {off: [False, False], all: [True, True], overrides: [True, False]}
    OFF = "off"
    ALL = "all"
    OVERRIDES = "overrides"

    def includes(self, override: bool) -> bool:
        return self == Recording.ALL or (self == Recording.OVERRIDES and override)


@dataclass(frozen=True, slots=True)
class RecordedStep:
    episode: int
    index: int
    observation: Any
    next_observation: Any
    action: int
    reward: float
    terminated: bool
    truncated: bool

    def messages(self, expected):
        """A missing step or reset breaks linkage, not the pause toggle itself."""
        if expected != (self.episode, self.index):
            yield Message(self.observation)
        yield Message(self.next_observation, Transition(self.action, self.reward, self.terminated))

    @property
    def link(self):
        return None if self.terminated or self.truncated else (self.episode, self.index + 1)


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
        expected = None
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
                        expected = None
                    for message in step.messages(expected):
                        stream.send(message)
                    expected = step.link
                    self.status = "connected"
                except (OSError, ValueError) as exc:
                    self.failed += 1
                    self.status = f"error: {exc}"
                    if stream is not None:
                        stream.close()
                    stream = None
                    expected = None
                    retry_at = monotonic() + 1
        finally:
            if stream is not None:
                stream.close()

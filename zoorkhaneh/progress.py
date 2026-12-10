"""Terminal presentation and asynchronous delivery of host metric records."""

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, SimpleQueue
from threading import Lock
from typing import Self, TextIO, cast

from tqdm.auto import tqdm

from .config import TrainConfig

type Metric = int | float | list[float]
type LogRecord = dict[str, Metric]


class TrainingProgress:
    def __init__(self, args: TrainConfig, *, file: TextIO | None = None) -> None:
        self.offline = args.offline_updates is not None
        self.env = args.env
        if args.offline_updates is None:
            assert args.steps is not None
        self.collector = (
            None
            if self.offline
            else tqdm(
                total=((args.steps + args.envs - 1) // args.envs) * args.envs,
                desc=args.env + " collection",
                unit="step",
                position=0,
                dynamic_ncols=True,
                file=file,
            )
        )
        self.trainer = tqdm(
            total=args.offline_updates,
            desc=args.env + " training",
            unit=" update",
            position=0 if self.offline else 1,
            dynamic_ncols=True,
            file=file,
        )
        self.bar = self.trainer if self.offline else self.collector
        assert self.bar is not None
        self.stats: dict[str, str] = {}
        self.eval_version = -1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.trainer.close()
        if self.collector is not None:
            self.collector.close()

    @staticmethod
    def _advance(bar: tqdm, count: int) -> None:
        target = int(count) if bar.total is None else min(bar.total, int(count))
        if bar.n < target:
            bar.update(target - bar.n)

    def advance(self, count: int) -> None:
        """Advance the primary axis: accepted experience or offline updates."""
        self._advance(self.bar, count)

    def advance_updates(self, count: int) -> None:
        """Advance the trainer on completed (not submitted) updates."""
        self._advance(self.trainer, count)

    def __call__(self, values: Mapping[str, Metric]) -> None:
        if "env_steps" not in values and "eval/env_steps" not in values:
            return
        version = cast(int, values.get("eval/actor_version", -1))
        if "eval/sample_mean_return" in values and self.eval_version <= version:
            self.eval_version = version
            self.stats["return"] = f"{values['eval/sample_mean_return']:.1f}"
            self.stats["greedy"] = f"{values['eval/actor_mean_return']:.1f}"
        if "train/loss" in values:
            self.stats["loss"] = f"{values['train/loss']:.4g}"
        self.trainer.set_postfix(self.stats, refresh=False)
        if "updates" in values:
            self.advance_updates(cast(int, values["updates"]))
        axis = "updates" if self.offline else "env_steps"
        eval_axis = "eval/actor_version" if self.offline else "eval/env_steps"
        total = self.bar.total
        assert total is not None
        target = min(total, cast(int, values.get(axis, self.bar.n)))
        if max(self.bar.n, target) == total:
            final = eval_axis in values and total <= cast(int, values[eval_axis])
            if final:
                self.bar.set_description_str(self.env + " evaluated", refresh=False)
            elif "env_steps" in values:
                self.bar.set_description_str(
                    self.env + (" trained" if self.offline else " collected"),
                    refresh=False,
                )
        self.advance(target)


class TrainingObserver:
    """Single consumer of ordered host metrics and coalesced progress counters.

    Only the observer thread touches tqdm or the external logging sink.
    GPU arrays and synchronization remain the responsibility of the trainer.
    """

    def __init__(
        self,
        args: TrainConfig,
        sink: Callable[[LogRecord], None] | None = None,
        *,
        file: TextIO | None = None,
    ) -> None:
        self.args = args
        self.sink = sink
        self.file = file
        self.events: SimpleQueue[LogRecord | None] = SimpleQueue()
        self.lock = Lock()
        self.primary = self.updates = 0

    def __enter__(self) -> Self:
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observer")
        self.future = self.worker.submit(self._consume)
        return self

    def __exit__(self, *exc: object) -> None:
        self.events.put(None)
        try:
            self.future.result()
        finally:
            self.worker.shutdown(wait=True)

    def advance(self, count: int) -> None:
        with self.lock:
            self.primary = max(self.primary, count)

    def advance_updates(self, count: int) -> None:
        with self.lock:
            self.updates = max(self.updates, count)

    def __call__(self, values: LogRecord) -> None:
        if self.future.done():
            self.future.result()
        self.events.put(values.copy())

    def _consume(self) -> None:
        with TrainingProgress(self.args, file=self.file) as progress:
            while True:
                with self.lock:
                    primary, updates = self.primary, self.updates
                progress.advance(primary)
                progress.advance_updates(updates)
                try:
                    values = self.events.get(timeout=0.1)
                except Empty:
                    continue
                if values is None:
                    # Re-read counters after receiving the shutdown sentinel.
                    with self.lock:
                        primary, updates = self.primary, self.updates
                    progress.advance(primary)
                    progress.advance_updates(updates)
                    return
                if self.sink is not None:
                    self.sink(values)
                progress(values)

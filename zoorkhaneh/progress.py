"""Terminal presentation only; metric payloads remain unchanged for W&B."""

from argparse import Namespace
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Self, TextIO, cast

from tqdm.auto import tqdm

type Metric = int | float | list[float]
type LogRecord = dict[str, Metric]


class TrainingProgress:
    def __init__(
        self, args: Namespace | SimpleNamespace, *, file: TextIO | None = None
    ) -> None:
        # The collector finishes full vector steps, rounding the target up.
        total = ((args.steps + args.envs - 1) // args.envs) * args.envs
        offline_updates = getattr(args, "offline_updates", None)
        self.offline = offline_updates is not None
        if self.offline:
            total = offline_updates
        self.env = args.env
        self.bar = tqdm(
            total=total,
            desc=args.env,
            unit="update" if self.offline else "step",
            dynamic_ncols=True,
            file=file,
        )
        self.stats = {}
        self.eval_version = -1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.bar.close()

    def advance(self, count: int) -> None:
        """Advance on accepted experience or completed offline updates."""
        total = self.bar.total
        assert total is not None
        target = min(total, int(count))
        if self.bar.n < target:
            self.bar.update(target - self.bar.n)

    def __call__(self, values: Mapping[str, Metric]) -> None:
        # Episode records are for W&B, not terminal output.
        if "env_steps" not in values and "eval/env_steps" not in values:
            return
        if "updates" in values:
            self.stats["updates"] = f"{values['updates']:,}"
        if "updates_per_s" in values:
            self.stats["upd/s"] = f"{values['updates_per_s']:,.0f}"
        if "transitions_per_s" in values:
            self.stats["env/s"] = f"{values['transitions_per_s']:,.0f}"
        version = cast(int, values.get("eval/actor_version", -1))
        if "eval/sample_mean_return" in values and self.eval_version <= version:
            self.eval_version = version
            self.stats["return"] = f"{values['eval/sample_mean_return']:.1f}"
            self.stats["greedy"] = f"{values['eval/actor_mean_return']:.1f}"
        self.bar.set_postfix(self.stats, refresh=False)
        axis = "updates" if self.offline else "env_steps"
        eval_axis = "eval/actor_version" if self.offline else "eval/env_steps"
        total = self.bar.total
        assert total is not None
        target = min(total, int(cast(int, values.get(axis, self.bar.n))))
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

"""Terminal presentation only; metric payloads remain unchanged for W&B."""
from tqdm.auto import tqdm


class TrainingProgress:
    def __init__(self, args, *, file=None):
        # The collector finishes full vector steps, rounding the target up.
        total = ((args.steps + args.envs - 1) // args.envs) * args.envs
        self.env = args.env
        self.bar = tqdm(total=total, desc=args.env, unit="step",
                        dynamic_ncols=True, file=file)
        self.stats = {}
        self.eval_version = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.bar.close()

    def advance(self, env_steps):
        """Advance on accepted experience; tqdm controls redraw frequency."""
        target = min(self.bar.total, int(env_steps))
        if target > self.bar.n:
            self.bar.update(target - self.bar.n)

    def __call__(self, values):
        # Episode records are for W&B, not terminal output.
        if "env_steps" not in values and "eval/env_steps" not in values:
            return
        if "updates" in values:
            self.stats["updates"] = f'{values["updates"]:,}'
        if "updates_per_s" in values:
            self.stats["upd/s"] = f'{values["updates_per_s"]:,.0f}'
        if "transitions_per_s" in values:
            self.stats["env/s"] = f'{values["transitions_per_s"]:,.0f}'
        version = values.get("eval/actor_version", -1)
        if "eval/sample_mean_return" in values and version >= self.eval_version:
            self.eval_version = version
            self.stats["return"] = f'{values["eval/sample_mean_return"]:.1f}'
            self.stats["greedy"] = f'{values["eval/actor_mean_return"]:.1f}'
        self.bar.set_postfix(self.stats, refresh=False)
        target = min(self.bar.total, int(values.get("env_steps", self.bar.n)))
        if max(self.bar.n, target) == self.bar.total:
            final = ("eval/env_steps" in values and
                     values["eval/env_steps"] >= self.bar.total)
            if final:
                self.bar.set_description_str(self.env + " evaluated", refresh=False)
            elif "env_steps" in values:
                self.bar.set_description_str(self.env + " collected", refresh=False)
        self.advance(target)

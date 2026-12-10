"""Train a discrete policy; configure CUDA before importing JAX."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from dataclasses import asdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from zoorkhaneh.config import TrainConfig


def configure_xla() -> None:
    """Enable CUDA while-loop capture unless the user chose otherwise."""
    if "--device=cpu" in sys.argv or any(
        a == "--device" and b == "cpu" for a, b in zip(sys.argv, sys.argv[1:])
    ):
        return
    if not Path("/dev/nvidiactl").exists():
        return
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_gpu_enable_command_buffer" not in flags:
        os.environ["XLA_FLAGS"] = (
            flags + " --xla_gpu_enable_command_buffer=+WHILE"
        ).strip()


def parse_train_config(argv: list[str] | None = None) -> TrainConfig:
    import tyro

    from zoorkhaneh import checkpoint
    from zoorkhaneh.config import CLI_MARKERS, TrainConfig, parse_config

    argv = sys.argv[1:] if argv is None else argv
    resume = None
    for i, arg in enumerate(argv):
        if arg == "--resume" and i + 1 < len(argv):
            resume = argv[i + 1]
        elif arg.startswith("--resume="):
            resume = arg.split("=", 1)[1]
    if resume is None:
        return parse_config(TrainConfig, argv)
    defaults = checkpoint.saved_config(checkpoint.metadata(resume))
    defaults.update(resume=resume, checkpoint_path=resume, load_replay=(), init_actor=None)
    return tyro.cli(TrainConfig, default=TrainConfig(**defaults), args=argv, config=CLI_MARKERS)


def main() -> None:
    configure_xla()
    from zoorkhaneh.progress import TrainingObserver
    from zoorkhaneh.trainer import resolve_run_config, train

    args = resolve_run_config(parse_train_config())
    print(f"seed={args.seed}", flush=True)
    if args.wandb:
        import wandb

        with wandb.init(
            project=args.wandb_project, name=args.wandb_name, config=asdict(args)
        ) as run:
            offline = args.offline_updates is not None
            for axis, metrics in [
                (
                    "updates" if offline else "env_steps",
                    ["train/*", "collection/*", "transitions_per_s", "updates_per_s"],
                ),
                ("rollout/env_steps", ["rollout/*"]),
                ("eval/actor_version" if offline else "eval/env_steps", ["eval/*"]),
            ]:
                run.define_metric(axis)
                for metric in metrics:
                    run.define_metric(metric, step_metric=axis)
            with TrainingObserver(args, run.log) as observer:
                train(
                    args,
                    observer,
                    progress_update=observer.advance,
                    training_update=observer.advance_updates,
                )
    else:
        with TrainingObserver(args) as observer:
            train(
                args,
                observer,
                progress_update=observer.advance,
                training_update=observer.advance_updates,
            )


if __name__ == "__main__":
    main()

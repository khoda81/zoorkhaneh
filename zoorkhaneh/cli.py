"""CLI startup: set CUDA compiler defaults before importing JAX."""

import os
import sys
from pathlib import Path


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


def main() -> None:
    configure_xla()
    from .train import main as train_main

    train_main()


if __name__ == "__main__":
    main()

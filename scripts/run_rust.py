"""Build and launch the embedded runtime with the active uv Python environment."""

import os
import sys
import sysconfig
from pathlib import Path

from scripts.train import configure_xla


def main() -> None:
    configure_xla()
    env = os.environ.copy()
    env["PYO3_PYTHON"] = sys.executable
    # Embedded CPython does not automatically discover the invoking venv.
    # Preserve the resolved import paths, including editable source installs.
    env["PYTHONPATH"] = os.pathsep.join(str(Path(p or ".").resolve()) for p in sys.path)
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir and sys.platform.startswith("linux"):
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (libdir, env.get("LD_LIBRARY_PATH")) if p
        )
    elif libdir and sys.platform == "darwin":
        env["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (libdir, env.get("DYLD_FALLBACK_LIBRARY_PATH")) if p
        )
    root = Path(__file__).resolve().parents[1]
    command = [
        "cargo", "run", "--release", "--manifest-path", str(root / "Cargo.toml"),
        "-p", "zoorkhaneh-runtime", "--", *sys.argv[1:],
    ]
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()

"""Build and launch the embedded runtime with the active uv Python environment."""

import os
import sys
import sysconfig
from pathlib import Path

from scripts.train import configure_xla


def main() -> None:
    configure_xla()
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYO3_PYTHON"] = sys.executable
    # Embedded CPython does not automatically discover the invoking venv.
    # Preserve the resolved import paths, including editable source installs.
    # Resolve the current checkout directly instead of depending on a
    # setuptools editable finder left over from an older package layout.
    paths = [root / "python", root, *(Path(p or ".").resolve() for p in sys.path)]
    env["PYTHONPATH"] = os.pathsep.join(map(str, dict.fromkeys(paths)))
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir and sys.platform.startswith("linux"):
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (libdir, env.get("LD_LIBRARY_PATH")) if p
        )
    elif libdir and sys.platform == "darwin":
        env["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (libdir, env.get("DYLD_FALLBACK_LIBRARY_PATH")) if p
        )
    args = sys.argv[1:]
    if args and args[0] == "--control":
        manifest = root / "rust/control/Cargo.toml"
        package = "zoorkhaneh-daemon"
        args = args[1:]
        lock = []
    else:
        manifest = root / "Cargo.toml"
        package = "zoorkhaneh-runtime"
        lock = ["--locked"]
    command = [
        "cargo", "run", *lock, "--release", "--manifest-path", str(manifest),
        "-p", package, "--", *args,
    ]
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()

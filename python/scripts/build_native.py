"""Explicitly build the native I/O extension; importing it never runs Cargo."""

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from scripts.control_bindings import generate_bindings


def root_path() -> Path:
    return Path(__file__).resolve().parents[2]


def library_path(root: Path) -> Path:
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    return root / "rust/control/target/release" / ("lib_native" + suffix)


def build(root: Path) -> None:
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    generate_bindings(root, env)
    env["PYO3_BUILD_EXTENSION_MODULE"] = "1"
    if sys.platform == "darwin":
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") +
                            " -C link-arg=-undefined -C link-arg=dynamic_lookup").strip()
    subprocess.run([
        "cargo", "build", "--locked", "--release", "--lib",
        "--manifest-path", str(root / "rust/control/Cargo.toml"),
        "--target-dir", str(root / "rust/control/target"),
        "-p", "zoorkhaneh-daemon",
    ], cwd=root, env=env, check=True)


@lru_cache(maxsize=1)
def load_native():
    path = library_path(root_path())
    if not path.is_file():
        raise SystemExit("Native I/O extension missing. Run: uv run python -m scripts.build_native")
    loader = importlib.machinery.ExtensionFileLoader("_native", str(path))
    spec = importlib.util.spec_from_file_location("_native", path, loader=loader)
    if spec is None:
        raise ImportError(f"cannot create a native module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def main():
    build(root_path())


if __name__ == "__main__":
    main()

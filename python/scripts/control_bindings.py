"""Build the current control module and regenerate both client interfaces."""

import subprocess
from pathlib import Path


def generate_bindings(root: Path, env: dict[str, str] | None = None) -> None:
    control = root / "rust/control"
    target = control / "target"
    wasm = target / "wasm32-unknown-unknown/release/zoorkhaneh_control.wasm"
    subprocess.run(
        [
            "cargo", "build", "--locked", "--manifest-path", str(control / "Cargo.toml"),
            "-p", "zoorkhaneh-control", "--release", "--target", "wasm32-unknown-unknown",
            "--target-dir", str(target),
        ],
        check=True, cwd=root, env=env,
    )
    for language, output in (
        ("rust", control / "client/src/module_bindings"),
        ("typescript", root / "dashboard/src/module_bindings"),
    ):
        subprocess.run(
            [
                "spacetime", "generate", "--yes", "--lang", language,
                "--bin-path", str(wasm), "--out-dir", str(output),
            ],
            check=True, cwd=root, env=env,
        )


def main() -> None:
    generate_bindings(Path(__file__).resolve().parents[2])


if __name__ == "__main__":
    main()

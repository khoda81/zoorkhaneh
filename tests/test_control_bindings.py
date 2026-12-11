import subprocess

import pytest

from scripts import control_bindings, train


def test_bindings_built_from_same_module(tmp_path, monkeypatch):
    commands = []
    env = {"PYO3_PYTHON": "python"}
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: commands.append((cmd, kwargs)))
    control_bindings.generate_bindings(tmp_path, env)
    assert len(commands) == 3
    build, rust, typescript = [cmd for cmd, _ in commands]
    assert build[:2] == ["cargo", "build"]
    assert build[build.index("--target") + 1] == "wasm32-unknown-unknown"
    assert rust[:2] == typescript[:2] == ["spacetime", "generate"]
    assert rust[rust.index("--lang") + 1] == "rust"
    assert typescript[typescript.index("--lang") + 1] == "typescript"
    assert rust[rust.index("--bin-path") + 1] == typescript[typescript.index("--bin-path") + 1]
    assert all(kw == {"check": True, "cwd": tmp_path, "env": env} for _, kw in commands)


def test_help_never_builds_or_loads_native(monkeypatch, capsys):
    monkeypatch.setattr(train.sys, "argv", ["zoorkhaneh", "--help"])
    monkeypatch.setattr(train, "load_native", lambda: pytest.fail("help loaded native extension"))
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "--uri" in output and "--capacity" in output and "--update-chunk" in output


def test_invalid_config_never_loads_native(monkeypatch):
    monkeypatch.setattr(train.sys, "argv", ["zoorkhaneh", "--capacity", "0"])
    monkeypatch.setattr(train, "load_native", lambda: pytest.fail("invalid CLI loaded extension"))
    with pytest.raises(SystemExit):
        train.main()


def test_explicit_native_build(tmp_path, monkeypatch):
    from scripts import build_native
    calls = []
    monkeypatch.setattr(build_native, "generate_bindings", lambda root, env: calls.append(("bindings", root, env.copy())))
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: calls.append(("cargo", cmd, kwargs)))
    build_native.build(tmp_path)
    assert [call[0] for call in calls] == ["bindings", "cargo"]
    assert "--lib" in calls[1][1]
    assert calls[1][2]["env"]["PYO3_BUILD_EXTENSION_MODULE"] == "1"

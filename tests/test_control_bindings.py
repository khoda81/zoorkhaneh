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


def test_control_launcher_generates_before_exec(monkeypatch):
    events = []
    monkeypatch.setattr(train, "configure_xla", lambda: None)
    monkeypatch.setattr(train.sys, "argv", ["train", "--control", "localhost", "db", "128"])
    monkeypatch.setattr(train, "generate_bindings", lambda root, env: events.append(("generate", env)))
    monkeypatch.setattr(train.os, "execvpe", lambda exe, cmd, env: events.append(("exec", cmd, env)))
    train.main()
    assert [event[0] for event in events] == ["generate", "exec"]
    assert "zoorkhaneh-daemon" in events[1][1]
    assert events[1][1][-3:] == ["localhost", "db", "128"]
    assert events[0][1] == events[1][2]


def test_failed_generation_does_not_launch(monkeypatch):
    monkeypatch.setattr(train, "configure_xla", lambda: None)
    monkeypatch.setattr(train.sys, "argv", ["train", "--control", "localhost", "db", "128"])

    def fail(*args):
        raise subprocess.CalledProcessError(1, ["spacetime", "generate"])

    monkeypatch.setattr(train, "generate_bindings", fail)
    monkeypatch.setattr(train.os, "execvpe", lambda *args: pytest.fail("launched with stale bindings"))
    with pytest.raises(subprocess.CalledProcessError):
        train.main()

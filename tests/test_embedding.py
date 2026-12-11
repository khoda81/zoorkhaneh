import os
import subprocess
import sys

import gymnasium as gym
import jax
import numpy as np
import pytest
from zoorkhaneh import actor_io, replay_io
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.experience import Batch
from zoorkhaneh.model import ModelSpec

from scripts import train


@pytest.fixture
def offline_args(tmp_path):
    cpu = jax.devices("cpu")[0]
    spec = ModelSpec.from_space(
        "zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,), dtype=np.float32), 2
    )
    actor = tmp_path / "input.npz"
    archive = tmp_path / "replay.npz"
    with jax.default_device(cpu):
        params = spec.build().init(jax.random.key(42))
    actor_io.save(actor, "example-v0", spec, ActorSnapshot(9, params))
    replay_io.save(
        archive,
        Batch(np.zeros((3, 4), np.float32), np.array([0, 1, 0], np.int32),
              np.ones(3, np.float32), np.zeros(3, bool), np.zeros((3, 4), np.float32)),
        "example-v0",
    )
    return [
        "--load-replay", str(archive),
        "--lane-capacity", "8", "--batch-size", "8", "--temporal-size", "2",
        "--gamma", ".99", "--lr", ".003", "--optimizer", "adam",
        "--seed", "42", "--device", "cpu",
        "initialization:load-actor", "--initialization.path", str(actor),
    ]


def test_native_trainer_reports_applied_config(offline_args):
    engine, env_id, config = train.create_trainer_with_config(offline_args)
    assert env_id == "example-v0"
    assert config.lr == .003 and config.optimizer == "adam"
    assert config.gamma == engine.gamma == .99
    assert config.batch_size == engine.batch_size == 8
    assert config.temporal_size == engine.temporal_size == 2
    assert config.lane_capacity == engine.replay.capacity == 8


def test_embedding_factory_and_actor_save(offline_args, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("offline embedding must not create an environment")

    monkeypatch.setattr(gym, "make", forbidden)
    engine, env_id = train.create_trainer(offline_args)
    assert engine.replay.size == 3
    engine.update(2)
    output = tmp_path / "trained.npz"
    train.save_actor(engine, env_id, str(output), 2)
    actual = actor_io.load(output, jax.devices("cpu")[0])
    assert actual.snapshot.version == 2
    for a, b in zip(jax.tree.leaves(actual.snapshot.actor), jax.tree.leaves(engine.policy.params)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(os.environ.get("ZOORKHANEH_TEST_RUST") != "1", reason="opt-in Rust integration")
def test_rust_runs_exact_target_and_matches_python(offline_args, tmp_path):
    output = tmp_path / "rust.npz"
    result = subprocess.run(
        [sys.executable, "-m", "scripts.train", "5", "2", str(output), *offline_args],
        check=True, capture_output=True, text=True, timeout=360,
    )
    assert "updates=5 target=5" in result.stdout
    actual = actor_io.load(output, jax.devices("cpu")[0])
    assert actual.snapshot.version == 5
    engine, _ = train.create_trainer(offline_args)
    for count in (2, 2, 1):
        engine.update(count)
    for a, b in zip(jax.tree.leaves(actual.snapshot.actor), jax.tree.leaves(engine.policy.params)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)


def test_launcher_uses_active_python_environment(monkeypatch):
    from pathlib import Path

    from scripts import train

    captured = {}
    monkeypatch.setattr(train, "configure_xla", lambda: None)
    monkeypatch.setattr(train.sys, "argv", ["train"])
    monkeypatch.setattr(train, "generate_bindings", lambda *args: pytest.fail("standalone mode must not generate control bindings"))
    monkeypatch.setattr(train.os, "execvpe", lambda exe, cmd, env: captured.update(env))
    train.main()
    paths = captured["PYTHONPATH"].split(os.pathsep)
    source = Path(train.__file__).resolve().parents[1]
    assert str(source) in paths
    assert captured["PYO3_PYTHON"] == sys.executable


def test_empty_native_trainer_accepts_experience(offline_args):
    start = offline_args.index("--load-replay")
    args = offline_args[:start] + offline_args[start + 2:]
    engine, _ = train.create_trainer(args)
    assert engine.replay.size == 0
    stream = 1
    obs = np.zeros(4, dtype="<f4").tobytes()
    train.append_experience(engine.replay, [
        (stream, obs, 0, 0, 0.0),
        (stream, obs, 3, 1, 1.0),
        (stream, None, 0, 0, 0.0),
    ])
    assert engine.replay.size == 1
    jax.block_until_ready(engine.update(1))


def test_fresh_actor_without_file(tmp_path, offline_args):
    shared = offline_args[2:-3]
    fresh = [
        *shared, "initialization:create-actor",
        "--initialization.env", "CartPole-v1",
        "--initialization.model", "zoorkhaneh.models.mlp",
    ]
    engine, env_id = train.create_trainer(fresh)
    assert env_id == "CartPole-v1"
    assert engine.replay.size == 0
    assert engine.policy.spec.num_actions == 2
    assert engine.policy.spec.obs_shape == (4,)
    again, _ = train.create_trainer(fresh)
    for a, b in zip(jax.tree.leaves(engine.policy.params),
                    jax.tree.leaves(again.policy.params)):
        np.testing.assert_array_equal(a, b)

    path = tmp_path / "missing.npz"
    load = [*shared, "initialization:load-actor", "--initialization.path", str(path)]
    with pytest.raises(FileNotFoundError):
        train.create_trainer(load)
    assert not path.exists()
    path.write_bytes(b"not an actor")
    with pytest.raises(ValueError):
        train.create_trainer(load)
    assert path.read_bytes() == b"not an actor"


def test_policy_bytes_match_current_weights(offline_args):
    engine, env_id = train.create_trainer(offline_args)
    engine.update(2)
    snapshot = actor_io.loads(train.policy_bytes(engine, env_id, 2), jax.devices("cpu")[0])
    assert snapshot.env == env_id and snapshot.snapshot.version == 2
    for a, b in zip(jax.tree.leaves(engine.policy.params),
                    jax.tree.leaves(snapshot.snapshot.actor)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(
    os.environ.get("ZOORKHANEH_TEST_CONTROL") != "1" or os.name != "posix",
    reason="opt-in native daemon SIGINT integration",
)
def test_idle_daemon_exits_on_sigint(offline_args, tmp_path):
    import signal
    import time

    # No database server required: the control thread retries in isolation.
    # Ephemeral ports avoid collisions with unrelated services.
    env = dict(os.environ, ZOORKHANEH_EXPERIENCE_ADDR="127.0.0.1:0",
               ZOORKHANEH_POLICY_ADDR="127.0.0.1:0")
    log = tmp_path / "daemon.log"
    with log.open("wb") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "scripts.train", "--control",
             "http://127.0.0.1:1", "test", "2", *offline_args[2:]],
            stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 300
            while b"policy endpoint:" not in log.read_bytes():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    pytest.fail(log.read_text(errors="replace"))
                time.sleep(.1)
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=10)
            deadline = time.monotonic() + 5
            while b"interrupted" not in log.read_bytes() and time.monotonic() < deadline:
                time.sleep(.05)
            assert b"interrupted" in log.read_bytes(), log.read_text(errors="replace")
        finally:
            # Even a failed test must not leave the trainer listening.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)

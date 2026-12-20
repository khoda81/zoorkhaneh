import os
import subprocess
import sys

import gymnasium as gym
import jax
import numpy as np
import pytest
from zoorkhaneh import actor_io
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.config import parse_config
from zoorkhaneh.engine.scheduler import PolicyWorker, stage_experience
from zoorkhaneh.model import ModelSpec

from scripts import train


def create_trainer(argv):
    return train.create_trainer(parse_config(train.TrainerConfig, argv))


@pytest.fixture
def trainer_args(tmp_path):
    cpu = jax.devices("cpu")[0]
    spec = ModelSpec.from_space(
        "zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,), dtype=np.float32), 2
    )
    actor = tmp_path / "input.npz"
    with jax.default_device(cpu):
        params = spec.build(gamma=.99).init(jax.random.key(42))
    actor_io.save(actor, "example-v0", spec, ActorSnapshot(9, params, 0.99))
    return [
        "--capacity", "8", "--batch-size", "8", "--temporal-size", "2",
        "--gamma", ".99", "--lr", ".003", "--optimizer", "adam",
        "--seed", "42", "--device", "cpu",
        "initialization:load-actor", "--initialization.path", str(actor),
    ]


def test_native_trainer_reports_applied_config(trainer_args):
    engine, env_id, config = create_trainer(trainer_args)
    assert env_id == "example-v0"
    assert config.lr == .003 and config.optimizer == "adam"
    assert config.gamma == engine.policy.definition.gamma == .99
    assert config.batch_size == engine.batch_size == 8
    assert config.temporal_size == engine.temporal_size == 2
    assert config.capacity == engine.replay.capacity == 8


def test_new_run_can_reuse_actor_weights_with_a_new_discount(trainer_args):
    trainer_args[trainer_args.index("--gamma") + 1] = "0.5"
    engine, _, _ = create_trainer(trainer_args)
    assert engine.policy.definition.gamma == 0.5


def test_missing_seed_is_resolved_once(trainer_args, monkeypatch, capsys):
    from zoorkhaneh import rng

    calls = []

    def random_seed(bits):
        calls.append(bits)
        return 12345

    monkeypatch.setattr(rng, "randbits", random_seed)
    i = trainer_args.index("--seed")
    args = trainer_args[:i] + trainer_args[i + 2:]
    engine, _, config = create_trainer(args)
    assert config.seed == 12345
    assert calls == [32]
    assert "seed=12345" in capsys.readouterr().out
    np.testing.assert_array_equal(jax.random.key_data(engine.state.key),
                                  jax.random.key_data(jax.random.key(12345)))
    _, _, config = create_trainer(trainer_args)
    assert config.seed == 42
    assert calls == [32]


def test_loaded_actor_does_not_create_environment(trainer_args, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("loading an actor must not create an environment")

    monkeypatch.setattr(gym, "make", forbidden)
    engine, env_id, _ = create_trainer(trainer_args)
    assert env_id == "example-v0"
    assert engine.replay.size == 0
    expected = actor_io.load(trainer_args[-1], jax.devices("cpu")[0])
    for a, b in zip(jax.tree.leaves(expected.snapshot.actor), jax.tree.leaves(engine.policy.params)):
        np.testing.assert_array_equal(a, b)


def test_empty_native_trainer_accepts_experience(trainer_args):
    engine, _, _ = create_trainer(trainer_args)
    assert engine.replay.size == 0
    stream = 1
    obs = np.zeros(4, dtype="<f4").tobytes()
    stage_experience(engine.replay, [
        (stream, obs, 0, 0, 0.0),
        (stream, obs, 3, 1, 1.0),
        (stream, None, 0, 0, 0.0),
    ])
    assert engine.replay.size == 0
    engine.replay.commit_staged()
    assert engine.replay.size == 1
    jax.block_until_ready(engine.update(1))


def test_fresh_actor_without_file(tmp_path, trainer_args):
    shared = trainer_args[:-3]
    fresh = [
        *shared, "initialization:create-actor",
        "--initialization.env", "CartPole-v1",
        "--initialization.model", "zoorkhaneh.models.mlp",
    ]
    engine, env_id, _ = create_trainer(fresh)
    assert env_id == "CartPole-v1"
    assert engine.replay.size == 0
    assert engine.policy.spec.num_actions == 2
    assert engine.policy.spec.obs_tree.shape == (4,)
    again, _, _ = create_trainer(fresh)
    for a, b in zip(jax.tree.leaves(engine.policy.params),
                    jax.tree.leaves(again.policy.params)):
        np.testing.assert_array_equal(a, b)

    path = tmp_path / "missing.npz"
    load = [*shared, "initialization:load-actor", "--initialization.path", str(path)]
    with pytest.raises(FileNotFoundError):
        create_trainer(load)
    assert not path.exists()
    path.write_bytes(b"not an actor")
    with pytest.raises(ValueError):
        create_trainer(load)
    assert path.read_bytes() == b"not an actor"


def test_policy_bytes_match_current_weights(trainer_args):
    engine, env_id, _ = create_trainer(trainer_args)
    obs = np.zeros(4, dtype="<f4").tobytes()
    stage_experience(engine.replay, [(1, obs, 0, 0, 0.0),
                                           (1, obs, 3, 1, 1.0),
                                           (1, None, 0, 0, 0.0)])
    engine.replay.commit_staged()
    engine.update(2)
    encoded = actor_io.dumps(env_id, engine.policy.spec, ActorSnapshot(2, engine.policy.params, 0.99))
    snapshot = actor_io.loads(encoded, jax.devices("cpu")[0])
    assert snapshot.env == env_id and snapshot.snapshot.version == 2
    for a, b in zip(jax.tree.leaves(engine.policy.params),
                    jax.tree.leaves(snapshot.snapshot.actor)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(
    os.environ.get("ZOORKHANEH_TEST_CONTROL") != "1" or os.name != "posix",
    reason="opt-in native daemon SIGINT integration",
)
def test_idle_daemon_exits_on_sigint(trainer_args, tmp_path):
    import signal
    import time

    # No database server required: the control thread retries in isolation.
    # Ephemeral ports avoid collisions with unrelated services.
    env = dict(os.environ, ZOORKHANEH_EXPERIENCE_ADDR="127.0.0.1:0",
               ZOORKHANEH_POLICY_ADDR="127.0.0.1:0")
    checkpoint = tmp_path / "shutdown.npz"
    log = tmp_path / "daemon.log"
    with log.open("wb") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "scripts.train",
             "--uri", "http://127.0.0.1:1", "--database", "test", "--update-chunk", "2", "--checkpoint", str(checkpoint), *trainer_args],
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
            resumed, _, _ = create_trainer([*trainer_args[:-3], "initialization:resume",
                                            "--initialization.path", str(checkpoint)])
            assert resumed.updates == 0 and not resumed.replay.size
        finally:
            # Even a failed test must not leave the trainer listening.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)

@pytest.mark.skipif(
    os.environ.get("ZOORKHANEH_TEST_CONTROL") != "1" or os.name != "posix",
    reason="opt-in native I/O integration",
)
def test_native_io_policy_and_experience(trainer_args):
    from select import select
    from time import monotonic

    from scripts.build_native import load_native
    from zoorkhaneh.collectors.stream import ExperienceStream
    from zoorkhaneh.experience import Message, Transition
    from zoorkhaneh.observation import ObservationCodec

    native = load_native()
    engine, env_id, _ = create_trainer(trainer_args)
    spec = engine.policy.spec
    codec = ObservationCodec(spec.storage_spec())
    io = native.Io("http://127.0.0.1:1", "test", "127.0.0.1:0", "127.0.0.1:0",
                   codec.schema, spec.num_actions, engine.replay.capacity)
    policy_url = f"http://{io.policy_address()}/policy"
    address = io.experience_address()
    worker = PolicyWorker(
        io, (0, engine.policy.params),
        lambda version, params: actor_io.dumps(env_id, spec, ActorSnapshot(version, params, engine.policy.definition.gamma)),
        native.PolicyBytes,
    )
    worker.start()
    try:
        # HTTP policy service operates without the learner entering its loop.
        snapshot = actor_io.download(policy_url, jax.devices("cpu")[0])
        assert snapshot.snapshot.version == 0
        with ExperienceStream(address, codec, spec.num_actions) as source:
            obs = np.zeros(spec.obs_tree.shape, np.float32)
            source.send(Message(obs))
            source.send(Message(obs, Transition(1, 2.5, False)))
        frames = []
        deadline = monotonic() + 5
        while len(frames) < 3 and monotonic() < deadline:
            assert select([io], [], [], max(0, deadline - monotonic()))[0]
            io.clear_wake()
            frames.extend(io.drain_experience())
        assert len(frames) == 3 and frames[-1][1] is None
        stage_experience(engine.replay, frames)
        engine.replay.commit_staged()
        assert engine.replay.size == 1
        state, _ = jax.block_until_ready(engine.update(1))
        worker.offer(1, state.params)
        actual = actor_io.download(policy_url, jax.devices("cpu")[0])
        assert actual.snapshot.version == 1
        for a, b in zip(jax.tree.leaves(state.params), jax.tree.leaves(actual.snapshot.actor)):
            np.testing.assert_array_equal(a, b)
    finally:
        worker.close()
        io.close()

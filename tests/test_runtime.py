import itertools
from dataclasses import replace

import pytest

from tests.settings import make_config, parse_training
from zoorkhaneh.runtime import train


def test_training_cli_keeps_repeatable_paths_and_flag_syntax():
    args = parse_training([
            "--gamma", "0.99",
            "--env",
            "MountainCar-v0",
            "--model",
            "zoorkhaneh.models.mlp",
            "--load-replay",
            "a.npz",
            "--load-replay",
            "b.npz",
            "--offline-updates",
            "5",
            "--wandb",
        ],
    )
    assert args == make_config(
        gamma=0.99, env="MountainCar-v0",
        load_replay=("a.npz", "b.npz"),
        offline_updates=5,
        wandb=True,
    )


@pytest.mark.parametrize("mutable_replay", [False, True])
def test_async_cpu_smoke(mutable_replay, tmp_path):
    args = parse_training([
            "--gamma", "0.99",
            "--device",
            "cpu",
            "--envs",
            "2",
            "--steps",
            "64",
            "--lane-capacity",
            "64",
            "--batch-size",
            "8",
            "--temporal-size",
            "4",
            "--collect-chunk",
            "4",
            "--update-chunk",
            "2",
            "--eval-episodes",
            "0",
        ],
    )
    actor_path = tmp_path / "actor.npz"
    args = replace(args, mutable_replay=mutable_replay, actor_path=str(actor_path))
    records = []
    accepted, completed = [], []
    result = train(
        args, records.append, progress_update=accepted.append,
        training_update=completed.append,
    )
    assert result["env_steps"] == 64
    assert result["updates"] > 0
    assert result["replay_size"] > 0
    episodes = [r for r in records if "rollout/episode_return" in r]
    assert result["collection/terminated"] == sum(
        r["rollout/terminated"] for r in episodes
    )
    assert result["collection/truncated"] == sum(
        r["rollout/truncated"] for r in episodes
    )
    assert 0 <= result["train/terminal_fraction"] <= 1
    assert accepted[-1] == result["env_steps"]
    assert completed[-1] == result["updates"]
    assert all(a < b for a, b in itertools.pairwise(completed))

    import jax

    from zoorkhaneh import actor_io

    published = actor_io.load(actor_path, jax.devices("cpu")[0])
    assert published.env == args.env
    assert published.snapshot.version == result["updates"]
    assert all(a < b for a, b in itertools.pairwise(accepted))
    assert all(isinstance(n, int) for n in accepted)


def test_collector_preserves_both_end_flags():
    from queue import Queue, SimpleQueue
    from threading import Event

    import gymnasium as gym
    import jax
    import numpy as np

    from zoorkhaneh.collectors import gymnasium as collector
    from zoorkhaneh.models.mlp import make_policy

    class Lane:
        def __init__(self, term, trunc):
            self.term, self.trunc = term, trunc
            self.t = 0

        def step(self, _action):
            self.t += 1
            end = self.t == 2
            return np.array([self.t]), 1.0, end and self.term, end and self.trunc, {}

        def reset(self):
            self.t = 0
            return np.array([0]), {}

    cpu = jax.devices("cpu")[0]
    envs = [Lane(True, False), Lane(False, True), Lane(True, True)]
    incoming, events = Queue(), SimpleQueue()
    policy = make_policy(gym.spaces.Box(-np.inf, np.inf, (1,)), 2)
    with jax.default_device(cpu):
        actor = policy.init(jax.random.key(0))
    collected = collector.collect(
        envs,
        np.zeros((3, 1), np.float32),
        collector.ActionSpace(gym.spaces.Discrete(2)),
        policy,
        collector.Mailbox(collector.ActorSnapshot(0, collector.cpu_snapshot(actor, cpu))),
        incoming,
        Event(),
        steps=18,
        chunk=3,
        jax_seed=0,
        cpu=cpu,
        events=events,
    )
    chunks = [incoming.get_nowait().steps for _ in range(incoming.qsize())]
    episodes = [events.get_nowait() for _ in range(events.qsize())]
    assert 18 <= collected < 21
    assert collected == sum(int(c.valid.sum()) for c in chunks)
    assert sum(int((~c.valid).sum()) for c in chunks) > 0
    assert len(episodes) == 8
    assert (
        sum(int(c.terminated.sum()) for c in chunks)
        == sum(e.terminated for e in episodes)
        == 6
    )
    assert (
        sum(int(c.truncated.sum()) for c in chunks)
        == sum(e.truncated for e in episodes)
        == 5
    )
    assert sum(e.terminated and e.truncated for e in episodes) == 3
    assert all(e.length == 2 and e.episode_return == 2.0 for e in episodes)


def test_collector_failure_reaches_training_thread(monkeypatch):
    import pytest

    from zoorkhaneh.collectors import gymnasium as collector

    def fail(*_args, **_kwargs):
        raise SystemExit("collector failed")

    monkeypatch.setattr(collector, "collect", fail)
    args = parse_training(["--gamma", "0.99", "--device", "cpu", "--lane-capacity", "4", "--eval-episodes", "0"]
    )
    with pytest.raises(SystemExit, match="collector failed"):
        train(args)


@pytest.mark.parametrize("mutable_replay", [False, True])
def test_preload_and_save_replay(tmp_path, mutable_replay):
    import gymnasium as gym
    import numpy as np

    from zoorkhaneh import replay_io

    from zoorkhaneh.engine import replay

    path, output = tmp_path / "demo.npz", tmp_path / "after.npz"
    env = gym.make("CartPole-v1")
    rows = []
    try:
        s, _ = env.reset(seed=42)
        for _ in range(16):
            sn, r, term, trunc, _ = env.step(0)
            rows.append((s, np.int32(0), np.float32(r), np.bool_(not term), sn))
            s = env.reset()[0] if term or trunc else sn
    finally:
        env.close()
    b = replay.Batch(*(np.stack(xs) for xs in zip(*rows)))
    replay_io.save(path, b, "CartPole-v1")
    args = parse_training([
            "--gamma", "0.99",
            "--device",
            "cpu",
            "--envs",
            "2",
            "--steps",
            "8",
            "--lane-capacity",
            "64",
            "--batch-size",
            "8",
            "--collect-chunk",
            "2",
            "--update-chunk",
            "2",
            "--eval-episodes",
            "0",
            "--load-replay",
            str(path),
            "--save-replay",
            str(output),
        ],
    )
    args = replace(args, mutable_replay=mutable_replay)
    result = train(args, lambda _: None)
    assert result["env_steps"] == 8
    assert result["replay_preloaded"] == 16
    assert result["replay_size"] == 24
    assert result["updates"] > 0
    assert len(replay_io.load(output, "CartPole-v1").reward) == 24


@pytest.mark.parametrize("mutable_replay", [False, True])
def test_frozen_training(tmp_path, monkeypatch, mutable_replay):
    import numpy as np

    from zoorkhaneh import replay_io

    from zoorkhaneh.engine import replay

    from zoorkhaneh.collectors import gymnasium as collector

    path, output = tmp_path / "demo.npz", tmp_path / "after.npz"
    # Sampling with replacement permits fewer transitions than the batch size.
    b = replay.Batch(
        np.zeros((3, 4), np.float32),
        np.zeros(3, np.int32),
        np.ones(3, np.float32),
        np.array([True, True, False]),
        np.zeros((3, 4), np.float32),
    )
    replay_io.save(path, b, "CartPole-v1")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("frozen replay must not collect or insert transitions")

    monkeypatch.setattr(collector, "collect", forbidden)
    monkeypatch.setattr(replay, "append_many", forbidden)
    monkeypatch.setattr(replay, "append_many_ref", forbidden)
    monkeypatch.setattr(
        collector,
        "evaluate",
        lambda *a: {"eval/sample_mean_return": 1.0, "eval/actor_mean_return": 2.0},
    )
    args = parse_training([
            "--gamma", "0.99",
            "--device",
            "cpu",
            "--envs",
            "2",
            "--offline-updates",
            "5",
            "--lane-capacity",
            "16",
            "--batch-size",
            "8",
            "--update-chunk",
            "2",
            "--eval-every",
            "2",
            "--eval-episodes",
            "1",
            "--load-replay",
            str(path),
            "--save-replay",
            str(output),
        ],
    )
    args = replace(args, mutable_replay=mutable_replay)
    records, progress = [], []
    result = train(args, records.append, progress_update=progress.append)
    assert result["env_steps"] == 0
    assert result["updates"] == 5  # two full scans, then one update
    assert result["replay_size"] == result["replay_preloaded"] == 3
    assert progress == [2, 4, 5]
    assert np.isfinite(result["train/loss"])
    evaluations = [r for r in records if "eval/actor_version" in r]
    assert evaluations[0]["eval/actor_version"] == 2
    assert evaluations[-1]["eval/actor_version"] == 5
    assert all(r["eval/env_steps"] == 0 for r in evaluations)
    assert not any("rollout/env_steps" in r for r in records)
    exported = replay_io.load(output, "CartPole-v1")
    for actual, expected in zip(exported[:-1], b[:-1]):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(exported.next_obs[b.bootstrap], b.next_obs[b.bootstrap])
    np.testing.assert_array_equal(exported.next_obs[~b.bootstrap], 0)


def test_frozen_requires_replay():
    import pytest

    with pytest.raises(ValueError, match="requires.*--load-replay"):
        make_config(gamma=0.99, offline_updates=10)


def test_partial_environment_creation_closes_previous_lanes(monkeypatch):
    from zoorkhaneh import runtime

    closed = []

    class Env:
        def close(self):
            closed.append(True)

    def make(_):
        if not hasattr(make, "called"):
            make.called = True
            return Env()
        raise RuntimeError("environment creation failed")

    monkeypatch.setattr(runtime.gym, "make", make)
    with pytest.raises(RuntimeError, match="environment creation failed"):
        train(make_config(gamma=0.99, device="cpu", envs=2))
    assert closed == [True]


def test_worker_shutdown_precedes_environment_close(monkeypatch):
    from zoorkhaneh import runtime

    order = []

    class Env:
        def close(self):
            order.append("close")

    def fail(_args, _saved, _path, _envs, workers, stop, _log, **_kwargs):
        from threading import Event

        started = Event()

        def collect_until_stopped():
            started.set()
            assert stop.wait(timeout=5), "collector was not signalled before shutdown"
            order.append("stop")

        workers.submit(collect_until_stopped)
        assert started.wait(timeout=5), "collector did not start"
        raise RuntimeError("training failed")

    monkeypatch.setattr(runtime.gym, "make", lambda _: Env())
    monkeypatch.setattr(runtime, "_run_training", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        train(make_config(gamma=0.99, device="cpu", envs=1))
    assert order == ["stop", "close"]


def test_online_single_transition_can_fill_large_batch():
    args = make_config(
        envs=1, lane_capacity=2, steps=1, batch_size=8,
        collect_chunk=1, update_chunk=1,
    )
    result = train(args, lambda _: None)
    assert result["env_steps"] == 1
    assert result["replay_size"] == 1
    assert result["updates"] > 0


@pytest.mark.parametrize("mutable_replay", [False, True])
@pytest.mark.parametrize("recover", [False, True])
def test_two_node_trainer_waits_after_truncation_padding(monkeypatch, mutable_replay, recover):
    import numpy as np

    from zoorkhaneh.engine import replay

    from zoorkhaneh.collectors import gymnasium as collector

    def collect(envs, initial_obs, actions, policy, mailbox, queue, stop, **kwargs):
        # A chunk ending in padding evicts its own earlier valid edge.
        # Optionally include a subsequent real transition to restore readiness.
        valid = [True, False] + ([True] if recover else [])
        n = len(valid)
        steps = replay.Step(
            np.zeros((n, 1), np.int32),
            np.asarray(valid, np.float32)[:, None],
            np.repeat(initial_obs[None], n, axis=0),
            np.zeros((n, 1), bool),
            np.asarray([True, False] + ([False] if recover else []))[:, None],
            np.asarray(valid)[:, None],
        )
        queue.put(collector.ExperienceChunk(0, steps))
        return sum(valid)

    monkeypatch.setattr(collector, "collect", collect)
    args = make_config(
        envs=1, lane_capacity=2, steps=2, batch_size=8, temporal_size=3,
        collect_chunk=3, update_chunk=1, mutable_replay=mutable_replay,
    )
    result = train(args, lambda _: None)
    assert result["env_steps"] == 1 + int(recover)
    assert result["replay_size"] == int(recover)
    assert (result["updates"] > 0) == recover

from io import StringIO

from zoorkhaneh.config import TrainConfig
from zoorkhaneh.progress import TrainingProgress


def test_progress_and_eval_do_not_change_metrics():
    output = StringIO()
    args = TrainConfig(env="CartPole-v1", steps=9, envs=4)
    with TrainingProgress(args, file=output) as progress:
        assert progress.bar.total == 12
        progress({"rollout/env_steps": 4, "rollout/episode_return": 2})
        assert progress.bar.n == 0
        values = {
            "env_steps": 8,
            "updates": 64,
            "updates_per_s": 1000.0,
            "transitions_per_s": 2000.0,
        }
        saved = values.copy()
        progress(values)
        assert values == saved
        assert progress.bar.n == 8
        progress(
            {
                "eval/env_steps": 4,
                "eval/actor_version": 10,
                "eval/sample_mean_return": 20.0,
                "eval/actor_mean_return": 30.0,
            }
        )
        assert progress.bar.n == 8
        progress(
            {
                "eval/env_steps": 4,
                "eval/actor_version": 1,
                "eval/sample_mean_return": 0.0,
                "eval/actor_mean_return": 0.0,
            }
        )
        assert progress.stats["return"] == "20.0"
        progress({"env_steps": 12, "updates": 128})
        progress({"env_steps": 12, "updates": 128})
        assert progress.bar.n == 12
        progress(
            {
                "eval/env_steps": 12,
                "eval/actor_version": 128,
                "eval/sample_mean_return": 500.0,
                "eval/actor_mean_return": 500.0,
            }
        )
        assert progress.stats["return"] == "500.0"
    assert "500.0" in output.getvalue()
    assert "evaluated" in output.getvalue()


def test_advance_counts_every_chunk_without_forcing_redraw(monkeypatch):
    args = TrainConfig(env="CartPole-v1", steps=100, envs=4)
    with TrainingProgress(args, file=StringIO()) as progress:
        # Prevent tqdm's own redraw during this test. The counter should
        # still advance on every accepted chunk, with no forced refresh.
        progress.bar.mininterval = float("inf")
        redraws = []
        monkeypatch.setattr(progress.bar, "refresh", lambda *a, **k: redraws.append(1))
        for count in (4, 8, 12, 16):
            progress.advance(count)
            assert progress.bar.n == count
        progress({"env_steps": 12, "updates": 64})
        progress(
            {
                "eval/env_steps": 8,
                "eval/actor_version": 64,
                "eval/sample_mean_return": 10.0,
                "eval/actor_mean_return": 12.0,
            }
        )
        assert progress.bar.n == 16
        assert progress.stats["return"] == "10.0"
        progress.advance(100)
        progress({"env_steps": 100, "updates": 128})
        assert progress.bar.n == 100
        assert redraws == []


def test_offline_progress_uses_updates():
    args = TrainConfig(
        env="CartPole-v1",
        steps=100,
        envs=4,
        offline_updates=5,
        load_replay=("demo.npz",),
    )
    output = StringIO()
    with TrainingProgress(args, file=output) as progress:
        assert progress.bar.total == 5
        assert progress.bar.unit == "update"
        progress.advance(2)
        progress({"env_steps": 0, "updates": 2})
        progress(
            {
                "eval/env_steps": 0,
                "eval/actor_version": 2,
                "eval/sample_mean_return": 10.0,
                "eval/actor_mean_return": 12.0,
            }
        )
        assert progress.bar.n == 2
        progress.advance(5)
        progress({"env_steps": 0, "updates": 5})
        assert progress.bar.desc.endswith("trained")
        progress(
            {
                "eval/env_steps": 0,
                "eval/actor_version": 5,
                "eval/sample_mean_return": 11.0,
                "eval/actor_mean_return": 13.0,
            }
        )
        assert progress.bar.n == 5
        assert progress.bar.desc.endswith("evaluated")

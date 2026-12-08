from io import StringIO
from types import SimpleNamespace

from zoorkhaneh.progress import TrainingProgress


def test_progress_and_eval_do_not_change_metrics():
    output = StringIO()
    args = SimpleNamespace(env="CartPole-v1", steps=9, envs=4)
    with TrainingProgress(args, file=output) as progress:
        assert progress.bar.total == 12
        progress({"rollout/env_steps": 4, "rollout/episode_return": 2})
        assert progress.bar.n == 0
        values = {"env_steps": 8, "updates": 64, "updates_per_s": 1000.,
                  "transitions_per_s": 2000.}
        saved = values.copy()
        progress(values)
        assert values == saved
        assert progress.bar.n == 8
        progress({"eval/env_steps": 4, "eval/actor_version": 10,
                  "eval/sample_mean_return": 20., "eval/actor_mean_return": 30.})
        assert progress.bar.n == 8
        progress({"eval/env_steps": 4, "eval/actor_version": 1,
                  "eval/sample_mean_return": 0., "eval/actor_mean_return": 0.})
        assert progress.stats["return"] == "20.0"
        progress({"env_steps": 12, "updates": 128})
        progress({"env_steps": 12, "updates": 128})
        assert progress.bar.n == 12
        progress({"eval/env_steps": 12, "eval/actor_version": 128,
                  "eval/sample_mean_return": 500., "eval/actor_mean_return": 500.})
        assert progress.stats["return"] == "500.0"
    assert "500.0" in output.getvalue()
    assert "evaluated" in output.getvalue()

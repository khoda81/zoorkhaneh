from dataclasses import replace

import pytest

from zoorkhaneh import rng
from zoorkhaneh.config import TrainConfig, parse_config
from zoorkhaneh.train import resolve_run_config
from zoorkhaneh.view import ViewConfig


def test_unset_seed_resolved_once(monkeypatch):
    monkeypatch.setattr(rng, "randbits", lambda n: 12345)
    assert TrainConfig().seed is None
    assert parse_config(ViewConfig, ["--actor-path", "actor.npz"]).seed is None
    args = resolve_run_config(TrainConfig())
    assert args.seed == 12345
    assert resolve_run_config(args) == args
    assert resolve_run_config(replace(args, seed=0)).seed == 0


def test_seed_streams():
    a = rng.spawn_seeds(42, 4)
    assert len(set(a)) == 4
    assert rng.spawn_seeds(42, 4) == a
    assert rng.spawn_seeds(42, 4, offset=10) != a
    with pytest.raises(ValueError):
        rng.resolve_seed(-1)
    with pytest.raises(ValueError):
        rng.resolve_seed(2**32)


def test_resume_seed(monkeypatch):
    from zoorkhaneh import checkpoint

    config = {"seed": 42, "load_replay": []}
    monkeypatch.setattr(checkpoint, "metadata", lambda _: {"format": 2, "config": config})
    args = TrainConfig(resume="run.ckpt")
    assert resolve_run_config(args).seed == 42
    with pytest.raises(ValueError, match="original run seed"):
        resolve_run_config(replace(args, seed=7))

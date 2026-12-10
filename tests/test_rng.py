from dataclasses import replace

import pytest

from scripts.view import ViewConfig
from tests.settings import make_config
from zoorkhaneh import rng
from zoorkhaneh.config import parse_config
from zoorkhaneh.trainer import resolve_run_config


def test_unset_seed_resolved_once(monkeypatch):
    monkeypatch.setattr(rng, "randbits", lambda n: 12345)
    assert make_config(gamma=0.99).seed is None
    assert parse_config(ViewConfig, ["--actor-path", "actor.npz"]).seed is None
    args = resolve_run_config(make_config(gamma=0.99))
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
    args = make_config(gamma=0.99, resume="run.ckpt")
    assert resolve_run_config(args).seed == 42
    with pytest.raises(ValueError, match="original run seed"):
        resolve_run_config(replace(args, seed=7))

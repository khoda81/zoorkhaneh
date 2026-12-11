import pytest
from scripts.play import PlayConfig
from zoorkhaneh import rng
from zoorkhaneh.config import parse_config


def test_unset_seed_resolution(monkeypatch):
    monkeypatch.setattr(rng, "randbits", lambda n: 12345)
    args = parse_config(PlayConfig, ["--actor-path", "actor.npz"])
    assert args.seed is None
    assert rng.resolve_seed(args.seed) == 12345
    assert rng.resolve_seed(0) == 0


def test_seed_streams():
    a = rng.spawn_seeds(42, 4)
    assert len(set(a)) == 4
    assert rng.spawn_seeds(42, 4) == a
    assert rng.spawn_seeds(42, 4, offset=10) != a
    with pytest.raises(ValueError):
        rng.resolve_seed(-1)
    with pytest.raises(ValueError):
        rng.resolve_seed(2**32)


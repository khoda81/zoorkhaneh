import pytest

from zoorkhaneh.config import TrainConfig


@pytest.mark.parametrize("kwargs,message", [
    ({"envs": 0}, "envs: expected a positive integer, got 0"),
    ({"capacity": 65}, "capacity (65) must be divisible by envs (8)"),
    ({"gamma": 2}, "gamma: expected a value in [0, 1], got 2"),
    ({"lr": -1}, "lr: expected a finite positive value, got -1"),
])
def test_invalid_config_identifies_field(kwargs, message):
    with pytest.raises(ValueError) as error:
        TrainConfig(**kwargs)
    assert str(error.value) == message

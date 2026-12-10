from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from zoorkhaneh.collectors.gymnasium import ActionSpace
from zoorkhaneh.engine import replay
from zoorkhaneh.models.layers import CNNEncoder
from zoorkhaneh.models.mlp import make_policy

from zoorkhaneh import model


@pytest.mark.parametrize("shape", [(63,), (16,), (65,)])
def test_cnn_shape_contract(shape):
    with pytest.raises(AssertionError):
        _ = CNNEncoder(shape, (16, 32, 64)).embed_dim


@pytest.mark.parametrize("lanes,lane_capacity", [(0, 8), (2, 1), (2, 2**30), (1, 2**31)])
def test_ring_capacity_contract(lanes, lane_capacity):
    with pytest.raises(AssertionError):
        replay.init(np.zeros((lanes, 4), np.float32), lane_capacity)


@pytest.mark.parametrize("space", [
    gym.spaces.Discrete(2, start=1),
    gym.spaces.MultiDiscrete([2, 2]),
    gym.spaces.Box(-np.inf, np.inf, (4,)),
    gym.spaces.Box(-1, 1, (2, 2)),
])
def test_action_space_contract(space):
    with pytest.raises(AssertionError):
        ActionSpace(space)


def test_model_factory_return_contract(monkeypatch):
    space = gym.spaces.Box(-1, 1, (4,))
    spec = model.ModelSpec.from_space("example", space, 2)
    for result in (None, make_policy(space, 3)):
        monkeypatch.setattr(
            model, "import_module",
            lambda _, result=result: SimpleNamespace(make_policy=lambda *_: result),
        )
        with pytest.raises(AssertionError):
            spec.build(space)

import gymnasium as gym
import jax
import numpy as np
import pytest
from scripts.play import PlayConfig
from zoorkhaneh.actor_io import ActorFile
from zoorkhaneh.collectors.decision import Actor, Choice
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.config import LatentMode, parse_config
from zoorkhaneh.model import ModelSpec


@pytest.fixture
def snapshot():
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,)), 2)
    return ActorFile(
        "CartPole-v1",
        spec,
        ActorSnapshot(2, spec.build().init(jax.random.key(42)), 0.99),
    )


def test_sampling_boundaries_and_pinning(snapshot):
    cpu = jax.devices("cpu")[0]
    x = np.zeros(4, np.float32)
    actor = Actor(snapshot, cpu, 1, x, LatentMode.EPISODE)
    initial = actor.z
    actor.finish(actor.choose(None), x, False, False)
    actor.move(cpu)
    actor.load(snapshot)
    assert actor.z == initial
    actor.finish(actor.choose(None), x, True, False)
    actor.reset(x)
    assert actor.z != initial
    frozen = actor.z
    actor.select(LatentMode.CONSTANT)
    actor.reset(x)
    assert actor.z == frozen
    actor.pin(0, -0.5)
    assert actor.z == (-0.5,)
    np.testing.assert_allclose(
        actor.prediction[0],
        snapshot.model.build().action_values(
            snapshot.snapshot.actor, x, np.array([-0.5], np.float32)
        ),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "terminated,truncated", [(False, False), (True, False), (False, True)]
)
def test_override_residual_uses_previous_latent_and_actual_successor(
    snapshot, terminated, truncated
):
    x, y = np.zeros(4, np.float32), np.ones(4, np.float32)
    actor = Actor(snapshot, jax.devices("cpu")[0], 1, x, LatentMode.STEP)
    old = actor.z
    agent = int(actor.prediction[0].argmax())
    action = 1 - agent
    expected = snapshot.model.build().residual(
        snapshot.snapshot.actor,
        x,
        action,
        -1.0,
        not terminated,
        y,
        np.array(old, np.float32),
        0.9,
    )
    choice = actor.choose(action)
    assert choice == Choice(agent, action)
    move = actor.finish(choice, y, terminated, truncated)
    if terminated or truncated:
        actor.reset(x)
    assert actor.z != old
    assert move.agent == agent
    assert -1.0 + 0.9 * move.bootstrap - move.q == pytest.approx(
        float(expected), abs=1e-6
    )


def test_player_latent_mode(snapshot):
    assert parse_config(PlayConfig, []).latent_mode is LatentMode.EPISODE
    for mode in LatentMode:
        assert (
            parse_config(PlayConfig, ["--latent-mode", mode.value]).latent_mode is mode
        )
    x = np.zeros(4, np.float32)
    actor = Actor(snapshot, jax.devices("cpu")[0], 3, x, LatentMode.CONSTANT)
    assert actor.z == (0.0,)
    agent = int(actor.prediction[0].argmax())
    assert actor.choose(None).action == agent
    assert actor.choose(agent) == Choice(agent, agent)
    assert actor.choose(0).action == 0
    actor.select(LatentMode.STEP)
    actor.pin(0, 0.25)
    actor.finish(actor.choose(0), x, False, False)
    assert actor.mode is LatentMode.CONSTANT and actor.z == (0.25,)

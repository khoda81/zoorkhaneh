from dataclasses import replace

import gymnasium as gym
import jax
import numpy as np
import pytest
from zoorkhaneh.actor_io import ActorFile
from zoorkhaneh.collectors.decision import Actor, Choice
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.model import ModelSpec


@pytest.fixture
def snapshot():
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,)), 2)
    return ActorFile(
        "CartPole-v1",
        spec,
        ActorSnapshot(2, spec.build(jax.random.key(42), p=0.01)),
    )


@pytest.mark.parametrize(
    "terminated,truncated", [(False, False), (True, False), (False, True)]
)
def test_override_residual_uses_actual_successor(snapshot, terminated, truncated):
    x, y = np.zeros(4, np.float32), np.ones(4, np.float32)
    actor = Actor(snapshot, jax.devices("cpu")[0], x)
    agent = actor.choose(None).agent
    action = 1 - agent
    policy = snapshot.snapshot.actor
    q = policy.values(x)[action]
    successor = policy.values(y)
    expected = -1.0 + (1 - policy.p) * (0 if terminated else successor.max()) - q
    choice = actor.choose(action)
    assert choice == Choice(agent, action)
    move = actor.finish(choice, y, terminated, truncated)
    if terminated or truncated:
        actor.reset(x)
    assert move is not None
    assert move.agent == agent
    assert (move.bootstrap - move.q) + (
        -1.0 - policy.p * move.bootstrap
    ) == pytest.approx(float(expected), abs=1e-6)


def test_preview_matches_collection_and_advances_only_on_steps(snapshot):
    x = np.zeros(4, np.float32)
    actor = Actor(snapshot, jax.devices("cpu")[0], x, seed=13)
    policy = snapshot.snapshot.actor
    latent = policy.initial_latent(jax.random.key(13))
    actions = []
    for _ in range(16):
        scores, latent = policy.action_values(x, latent)
        expected = Choice(int(scores.argmax()), None)
        assert actor.choose(None) == expected
        actor.load(snapshot)
        assert actor.choose(None) == expected
        assert actor.finish(expected, x, False, False).agent == expected.agent
        actions.append(expected.agent)
    assert set(actions) == {0, 1}


def test_refresh_invalidates_prediction_and_gap_uses_the_bellman_max(snapshot):
    x = np.ones(4, np.float32)
    actor = Actor(snapshot, jax.devices("cpu")[0], x)
    before = actor.prediction[0]
    policy = snapshot.snapshot.actor
    table = policy.evidence
    evidence = table._replace(
        keys=policy.encoder.encode(x)[None, :],
        valid=table.valid.at[0].set(True),
        action=table.action.at[0].set(1),
        target=table.target.at[0].set(1.0),
        high=table.high + 1,
    )
    updated = replace(policy, evidence=evidence)
    actor.load(snapshot._replace(snapshot=ActorSnapshot(3, updated)))
    assert not np.array_equal(before, actor.prediction[0])
    sampled = set()
    for _ in range(32):
        agent = actor.choose(None).action
        sampled.add(agent)
        assert actor.choose(0) == Choice(agent, 0)
        estimate = actor.finish(actor.choose(0), x, False, False)
        assert estimate.gap == pytest.approx(2 / 3)
        assert estimate.bootstrap == pytest.approx(2 / 3)
    assert sampled == {0, 1}

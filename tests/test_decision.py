import jax
import numpy as np
import pytest
from scripts.play import PlayConfig
from zoorkhaneh.actor_io import ActorFile
from zoorkhaneh.collectors.decision import Actor
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.config import LatentMode, parse_config
from zoorkhaneh.model import ModelSpec


@pytest.fixture
def snapshot():
    spec = ModelSpec("zoorkhaneh.models.mlp", (4,), 2)
    return ActorFile(
        "CartPole-v1", spec, ActorSnapshot(2, spec.build().init(jax.random.key(42)))
    )


def test_sampling_boundaries_and_pinning(snapshot):
    cpu = jax.devices("cpu")[0]
    x = np.zeros(4, np.float32)
    actor = Actor(snapshot, cpu, 1, x, LatentMode.EPISODE)
    initial = actor.z
    actor.finish(0, False, 1.0, x, False, False)
    actor.move(cpu)
    actor.load(snapshot)
    assert actor.z == initial
    actor.finish(0, False, 1.0, x, True, False)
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
    action = int(actor.prediction[0].argmin())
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
    move = actor.finish(action, True, -1.0, y, terminated, truncated)
    if terminated or truncated:
        actor.reset(x)
    assert actor.z != old
    assert move.human and move.action == action and move.z == old
    assert move.residual(0.9) == pytest.approx(float(expected), abs=1e-6)


def test_player_latent_mode(snapshot):
    assert parse_config(PlayConfig, []).latent_mode is LatentMode.EPISODE
    for mode in LatentMode:
        assert (
            parse_config(PlayConfig, ["--latent-mode", mode.value]).latent_mode is mode
        )
    x = np.zeros(4, np.float32)
    actor = Actor(snapshot, jax.devices("cpu")[0], 3, x, LatentMode.CONSTANT)
    assert actor.z == (0.0,)
    assert actor.choose(None) == int(actor.prediction[0].argmax())
    assert actor.choose(0) == 0
    actor.select(LatentMode.STEP)
    actor.pin(0, 0.25)
    actor.finish(0, True, 1.0, x, False, False)
    assert actor.mode is LatentMode.CONSTANT and actor.z == (0.25,)


def test_slider_pins_gaussian_quantiles_without_stepping(snapshot, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pg = pytest.importorskip("pygame")
    from scripts.play_ui import HUD

    pg.font.init()
    try:
        hud = HUD(snapshot.env, None)
        actor = Actor(
            snapshot,
            jax.devices("cpu")[0],
            5,
            np.zeros(4, np.float32),
            LatentMode.EPISODE,
        )
        hud.canvas = pg.Surface((420, 260))
        hud.pointer = (0, 0)
        hud.latent(actor, 20, 362)
        slider = hud.slider
        hud.handle(
            pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=slider.center), actor
        )
        assert actor.mode is LatentMode.CONSTANT and actor.z == (0.0,)
        pos = (slider.left + 3 * slider.width // 4, slider.centery)
        hud.handle(pg.event.Event(pg.MOUSEMOTION, pos=pos), actor)
        assert actor.z[0] == pytest.approx(0.67448975)
        hud.handle(
            pg.event.Event(pg.MOUSEBUTTONUP, pos=slider.topright, button=1), actor
        )
        assert np.isfinite(actor.z[0]) and 2 < actor.z[0]
    finally:
        pg.font.quit()

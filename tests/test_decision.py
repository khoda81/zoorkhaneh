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
    spec = ModelSpec("zoorkhaneh.models.mlp", (4,), 2)
    return ActorFile(
        "CartPole-v1", spec, ActorSnapshot(2, spec.build().init(jax.random.key(42)), 0.99)
    )


def test_sampling_boundaries_and_pinning(snapshot):
    cpu = jax.devices("cpu")[0]
    x = np.zeros(4, np.float32)
    actor = Actor(snapshot, cpu, 1, x, LatentMode.EPISODE)
    initial = actor.z
    actor.finish(actor.choose(None), 1.0, x, False, False)
    actor.move(cpu)
    actor.load(snapshot)
    assert actor.z == initial
    actor.finish(actor.choose(None), 1.0, x, True, False)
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
    move = actor.finish(actor.choose(action), -1.0, y, terminated, truncated)
    if terminated or truncated:
        actor.reset(x)
    assert actor.z != old
    assert move.choice == Choice(agent, action)
    assert move.choice.action == action and move.z == old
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
    agent = int(actor.prediction[0].argmax())
    assert actor.choose(None).action == agent
    assert actor.choose(agent) == Choice(agent, agent)
    assert actor.choose(0).action == 0
    actor.select(LatentMode.STEP)
    actor.pin(0, 0.25)
    actor.finish(actor.choose(0), 1.0, x, False, False)
    assert actor.mode is LatentMode.CONSTANT and actor.z == (0.25,)


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pg = pytest.importorskip("pygame")
    pg.display.init()
    pg.font.init()
    pg.display.set_mode((1120, 700))
    try:
        yield pg
    finally:
        pg.font.quit()
        pg.display.quit()


def draw_paused(hud, actor, controls):
    from types import SimpleNamespace

    from zoorkhaneh.collectors.player import Recording

    recorder = SimpleNamespace(status="idle", dropped=0, failed=0)
    frame = np.zeros((4, 4, 3), np.uint8)
    hud.draw(
        frame,
        actor,
        controls,
        1,
        0,
        0,
        None,
        None,
        30,
        False,
        Recording.OFF,
        recorder,
        None,
    )


def test_live_action_markers_follow_held_keys(window, snapshot, monkeypatch):
    from scripts.play_ui import HUD, MINT, YELLOW
    from zoorkhaneh.collectors.player import Input

    actor = Actor(
        snapshot, jax.devices("cpu")[0], 5, np.zeros(4, np.float32), LatentMode.CONSTANT
    )
    agent = int(actor.prediction[0].argmax())
    controls = Input({frozenset("a"): agent, frozenset("ad"): 1 - agent}, paused=True)
    hud = HUD("test", None)
    markers = {}

    def icon(name, x, y, color=None):
        # The recording button on the left also uses the human icon.
        if hud.canvas.get_width() // 2 < x and name in ("actor", "human"):
            markers[name] = (y, color)

    monkeypatch.setattr(hud, "icon", icon)

    def render():
        markers.clear()
        draw_paused(hud, actor, controls)

    render()
    row, color = markers["actor"]
    assert color == YELLOW and "human" not in markers
    controls.key_down("a")
    render()
    assert markers == {"actor": (row, MINT), "human": (row, MINT)}
    controls.key_down("d")
    render()
    assert markers["actor"] == (row, YELLOW)
    other, color = markers["human"]
    assert other != row and color == MINT
    controls.key_up("a")
    controls.key_up("d")
    render()
    assert markers == {"actor": (row, YELLOW)}
    assert controls.step() == (True, 1 - agent)


def test_paused_vector_slider_updates_visible_returns(window):
    from types import SimpleNamespace

    from scripts.play_ui import HUD
    from zoorkhaneh.algorithms.discrete import DiscretePolicy, Parameters
    from zoorkhaneh.collectors.player import Input
    from zoorkhaneh.models.layers import DenseDecoder, IdentityEncoder

    pg = window
    policy = DiscretePolicy.create(
        2, IdentityEncoder((4,)), lambda e, z, a: DenseDecoder(e, z, a, ()), 4
    )
    # Both Qs move together by less than the old label precision. The gap
    # stays exactly one, so only the live Q labels can change the panel.
    weights = np.zeros((8, 2), np.float32)
    weights[5] = 0.001
    params = Parameters((), ((weights, np.array([102, 101], np.float32)),))
    snapshot = SimpleNamespace(
        model=SimpleNamespace(build=lambda: policy), snapshot=ActorSnapshot(2, params, 0.99)
    )
    obs = np.zeros(4, np.float32)
    actor = Actor(snapshot, jax.devices("cpu")[0], 5, obs, LatentMode.EPISODE)
    hud = HUD("test", None)
    controls = Input({}, paused=True)

    def render():
        draw_paused(hud, actor, controls)
        assert controls.step() == (False, None)
        expected = policy.action_values(params, obs, np.asarray(actor.z, np.float32))
        np.testing.assert_allclose(actor.prediction[0], expected, atol=1e-6)
        # Compare only the action rows. The slider and timings also change.
        rows = pg.display.get_surface().subsurface((715, 385, 375, 155))
        return pg.image.tobytes(rows, "RGB")

    original = actor.z
    before = render()
    assert 1 in hud.sliders and 3 not in hud.sliders
    slider = hud.sliders[1]
    hud.handle(
        pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=slider.center), actor, controls
    )
    assert actor.mode is LatentMode.CONSTANT
    assert actor.z == (original[0], 0, *original[2:])
    middle = render()
    assert middle != before
    pos = (slider.left + 3 * slider.width // 4, slider.centery)
    hud.handle(pg.event.Event(pg.MOUSEMOTION, pos=pos), actor, controls)
    assert actor.z[1] == pytest.approx(0.67448975)
    assert render() != middle
    hud.handle(
        pg.event.Event(pg.MOUSEBUTTONUP, pos=slider.topright, button=1), actor, controls
    )
    assert np.isfinite(actor.z[1]) and 2 < actor.z[1]
    hud.pointer = slider.center
    hud.handle(pg.event.Event(pg.MOUSEWHEEL, y=-1), actor, controls)
    render()
    slider = hud.sliders[3]
    assert actor.z[3] == original[3]
    hud.handle(
        pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=slider.center), actor, controls
    )
    assert actor.z[3] == 0


def test_midpoint_input_owns_keystrokes_and_rejects_invalid_values(window, snapshot):
    from scripts.play_ui import HUD
    from zoorkhaneh.collectors.player import Input

    pg = window
    hud = HUD("test", None)
    controls = Input({frozenset("e"): 1}, paused=True)
    actor = Actor(
        snapshot, jax.devices("cpu")[0], 5, np.zeros(4, np.float32), LatentMode.EPISODE
    )

    def key(name):
        code = pg.key.key_code(name)
        event = pg.event.Event(
            pg.KEYDOWN, key=code, unicode=name if len(name) == 1 else "", mod=0
        )
        return hud.handle(event, actor, controls)

    key("tab")
    for char in "2e-3":
        key(char)
    assert key("return") is None
    assert hud.scale == 0.002
    assert controls.step() == (False, None)
    key("tab")
    key("0")
    assert key("return") is None
    assert hud.scale == 0.002
    assert key("escape") is None
    assert key("escape") == "escape"

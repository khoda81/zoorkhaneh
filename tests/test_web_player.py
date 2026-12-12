"""One real actor, a reused Gym buffer, and a local dashboard message stream."""

import json
from concurrent.futures import Future
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from scripts.play import PlayConfig, Player, PolicySource
from zoorkhaneh.actor_io import ActorFile
from zoorkhaneh.collectors.decision import Actor
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.collectors.player import Recording
from zoorkhaneh.config import LatentMode, parse_config
from zoorkhaneh.model import ModelSpec


def test_play_arguments():
    config = parse_config(
        PlayConfig,
        [
            "--render-mode",
            "paused",
            "--fps",
            "2.5",
            "--vsync",
            "--keys",
            '{"a":0,"w+d":1}',
        ],
    )
    assert config.keys == {"a": 0, "w+d": 1}
    assert config.fps == 2.5 and config.render_mode == "paused" and config.vsync
    assert parse_config(PlayConfig, ["--render-mode", "turbo"]).fps is None
    for value in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            PlayConfig(fps=value)
        with pytest.raises(ValueError):
            PlayConfig(refresh_seconds=value)


@pytest.fixture
def player():
    obs = np.zeros(4, np.float32)
    spec = ModelSpec("zoorkhaneh.models.mlp", (4,), 2)
    snapshot = ActorFile(
        "CartPole-v1",
        spec,
        ActorSnapshot(3, spec.build().init(jax.random.key(42)), 0.9),
    )
    actor = Actor(snapshot, jax.devices("cpu")[0], 4, obs, LatentMode.STEP)

    def step(action):
        obs[:] += 1
        return obs, 1.0, False, False, {}

    env = SimpleNamespace(
        step=step,
        metadata={},
        spec=None,
        render=lambda: np.zeros((4, 4, 3), np.uint8),
        reset=lambda: (np.zeros(4, np.float32), {}),
    )
    codec = SimpleNamespace(copy=np.copy, normalize=np.asarray, nbytes=16)
    saved = []
    recorder = SimpleNamespace(
        offer=saved.append, saved=saved, dropped=0, failed=0, status="idle"
    )
    return Player(env, actor, codec, recorder)


def test_skipped_override_records_real_transition_without_inference(
    player, monkeypatch
):
    z = player.actor.z

    def unexpected(*args):
        pytest.fail("override triggered inference")

    monkeypatch.setattr(player.actor, "_evaluate", unexpected)
    move, r, _, _ = player.advance(0, Recording.OVERRIDES, evaluate=False)
    assert move is None and r == 1
    assert player.actor.z != z
    (saved,) = player.recorder.saved
    assert saved.action == 0
    np.testing.assert_array_equal(saved.observation, np.zeros(4))
    np.testing.assert_array_equal(saved.next_observation, np.ones(4))


def test_skipped_first_step_after_reset_cannot_link_across_episodes(player):
    player.advance(0, Recording.ALL, evaluate=False)
    player.reset()
    player.advance(0, Recording.OFF, evaluate=False)
    player.advance(1, Recording.ALL, evaluate=False)
    first, second = player.recorder.saved
    assert [m.edge is None for m in second.messages(first.link)] == [True, False]


def test_review_does_not_change_live_decision(player):
    actor = player.actor
    before = actor.prediction
    z = actor.z
    values = actor.review([actor.observation, np.ones(4, np.float32)])
    np.testing.assert_allclose(values[0], before[0], atol=1e-6)
    assert z == actor.z and before is actor.prediction


def test_limit_replaces_outer_timeout_and_preserves_bootstrap(player):
    import gymnasium as gym

    with gym.make("CartPole-v1", max_episode_steps=2) as env:
        player = Player(env, player.actor, player.codec, player.recorder)
        player.actor.select(LatentMode.CONSTANT)
        player.reset()
        assert player.default_limit == player.limit == 2
        player.set_limit(3)
        for action in (0, 1, 0):
            estimate, _, terminal, truncated = player.advance(action, Recording.ALL)
            assert not terminal and truncated == (player.steps == 3)
        assert estimate.bootstrap == float(player.actor.prediction[0].max())
        last = player.recorder.saved[-1]
        assert last.truncated and not last.terminated and last.link is None
        np.testing.assert_array_equal(last.next_observation, player.actor.observation)
        player.reset()
        assert player.limit == 3
        player.advance(0, Recording.OFF)
        player.set_limit(None)
        assert player.steps == 1 and player.limit == 2
        assert player.advance(1, Recording.OFF)[3]


def test_nested_limit_is_preserved(player):
    import gymnasium as gym

    with gym.make("CartPole-v1", max_episode_steps=2) as env:
        wrapped = gym.wrappers.TransformObservation(
            env, lambda x: x, env.observation_space
        )
        player = Player(wrapped, player.actor, player.codec, player.recorder)
        assert player.limit == player.limit_ceiling == 2
        with pytest.raises(ValueError):
            player.set_limit(3)
        player.set_limit(1)
        player.reset()
        assert player.advance(0, Recording.OFF)[3]


def test_dashboard_frames_and_paused_edits(player):
    pytest.importorskip("websockets")
    pytest.importorskip("PIL")
    from scripts.play_web import run

    cpu = player.actor.device

    class Requests:
        def __init__(self):
            self.messages = []

        def send(self, message):
            self.messages.append(message)

        def __iter__(self):
            for command in [
                {"op": "reset", "remember": True},
                {"op": "pin", "index": 0, "value": 0.5},
                {"op": "device", "device": str(cpu)},
                {"op": "limit", "steps": 1},
                {"op": "step", "override": 0, "recording": "off", "preview": False},
                {"op": "review"},
            ]:
                yield json.dumps({"preview": True, **command})

    ws = Requests()
    source = SimpleNamespace()
    run(ws, player, source, PlayConfig(), "CartPole-v1", {"a": 0}, {str(cpu): cpu})
    hello, *packets = ws.messages
    assert json.loads(hello)["devices"] == [str(cpu)]
    assert json.loads(hello)["gamma"] == 0.9
    states = []
    for packet, has_image in zip(
        packets, [True, False, False, False, True, False], strict=True
    ):
        end = 4 + int.from_bytes(packet[:4], "little")
        assert packet[end:].startswith(b"\xff\xd8") is has_image
        states.append(json.loads(packet[4:end]))
    initial, pin, switched, limited, step, review = states
    assert initial["limit"] is None
    assert limited["limit"] == 1 and limited["step"] == 0
    assert step["done"] and step["move"]["truncated"] and not step["move"]["terminated"]
    assert switched["device"] == str(cpu) and switched["step"] == 0
    assert switched["z"] == pin["z"] and switched["q"] == pin["q"]
    assert pin["step"] == 0 and pin["q"] != initial["q"] and pin["mode"] == "constant"
    assert step["q"] is None and step["move"]["estimate"] is None
    assert review["step"] == 1 and len(review["review"]) == 2
    np.testing.assert_allclose(review["review"][0], pin["q"], atol=1e-6)


def test_policy_adoption_respects_selected_boundaries(player):
    pytest.importorskip("websockets")
    pytest.importorskip("PIL")
    from scripts.play_web import run

    initial = player.actor.snapshot
    fresh = initial._replace(snapshot=ActorSnapshot(4, initial.snapshot.actor, 0.9))
    source = PolicySource(lambda: fresh, initial)

    class Client:
        def __init__(self):
            self.states = []

        def send(self, packet):
            if isinstance(packet, bytes):
                self.states.append(
                    json.loads(packet[4 : 4 + int.from_bytes(packet[:4], "little")])
                )

        def __iter__(self):
            yield '{"op":"poll","preview":false,"policy":"hold"}'
            yield '{"op":"step","preview":true,"recording":"off","override":null,"policy":"refresh"}'

    client = Client()
    try:
        run(client, player, source, PlayConfig(), "CartPole-v1", {}, {})
        first, next_state = client.states
        assert first["version"] == next_state["move"]["version"] == 3
        assert next_state["version"] == 4
    finally:
        source.close()


def test_timed_policy_only_adopts_completed_requests_while_live(player):
    pytest.importorskip("websockets")
    pytest.importorskip("PIL")
    from scripts.play_web import run

    initial = player.actor.snapshot
    requests = []

    def request():
        future = Future()
        requests.append(future)
        return future

    def complete(version):
        fresh = initial._replace(
            snapshot=ActorSnapshot(version, initial.snapshot.actor, 0.9)
        )
        requests[-1].set_result((fresh, None))

    class Client:
        def send(self, packet):
            pass

        def __iter__(self):
            prefetch = '{"op":"poll","preview":false,"policy":"prefetch"}'
            live = '{"op":"poll","preview":false,"policy":"live"}'
            yield prefetch
            yield live
            assert player.actor.snapshot is initial
            complete(4)
            yield live
            assert player.actor.snapshot.snapshot.version == 4
            yield prefetch
            yield '{"op":"poll","preview":false,"policy":"hold"}'
            complete(5)
            yield live
            assert player.actor.snapshot.snapshot.version == 4

    run(
        Client(),
        player,
        SimpleNamespace(request=request),
        PlayConfig(),
        "CartPole-v1",
        {},
        {},
    )

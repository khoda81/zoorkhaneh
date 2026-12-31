"""One real actor, a reused Gym buffer, and a local dashboard message stream."""

import asyncio
import json
from concurrent.futures import Future
from types import SimpleNamespace

import gymnasium as gym
import jax
import numpy as np
import pytest
from scripts.play import PlayConfig, Player, PolicySource
from scripts.play_session import Session, commands
from zoorkhaneh.actor_io import ActorFile
from zoorkhaneh.collectors.decision import Actor
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.collectors.player import Recording
from zoorkhaneh.config import parse_config
from zoorkhaneh.model import ModelSpec


def test_play_arguments():
    config = parse_config(
        PlayConfig, ["--port", "8020", "--origin", "https://example.org", "--host", "0.0.0.0"]
    )
    assert config.port == 8020 and config.origin == "https://example.org"
    assert config.host == "0.0.0.0"
    assert PlayConfig().host == "127.0.0.1"
    with pytest.raises(SystemExit):
        parse_config(PlayConfig, ["--fps", "30"])


@pytest.fixture
def player():
    obs = np.zeros(4, np.float32)
    spec = ModelSpec.from_space("zoorkhaneh.models.mlp", gym.spaces.Box(-1, 1, (4,)), 2)
    snapshot = ActorFile(
        "CartPole-v1",
        spec,
        ActorSnapshot(3, spec.build(jax.random.key(42), p=.1)),
    )
    actor = Actor(snapshot, jax.devices("cpu")[0], obs)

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

    def unexpected(*args):
        pytest.fail("override triggered inference")

    monkeypatch.setattr(player.actor, "_evaluate", unexpected)
    move, r, _, _ = player.advance(0, Recording.OVERRIDES, evaluate=False)
    assert move is None and r == 1
    assert player.actor._prediction is None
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
    values = actor.review([actor.observation, np.ones(4, np.float32)])
    np.testing.assert_allclose(values[0], before[0], atol=1e-6)
    assert before is actor.prediction


def test_limit_replaces_outer_timeout_and_preserves_bootstrap(player):
    with gym.make("CartPole-v1", max_episode_steps=2) as env:
        player = Player(env, player.actor, player.codec, player.recorder)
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


def command(op, **fields):
    return commands.validate_json(json.dumps({"op": op, **fields}))


@pytest.fixture
def session(player):
    cpu = player.actor.device
    source = PolicySource(lambda: None, player.actor.snapshot)
    try:
        yield Session(player, source, {str(cpu): cpu})
    finally:
        source.close()


def configure(session, now=0, **changes):
    settings = {
        "rate": 20,
        "videoFps": 5,
        "autoReset": False,
        "preview": True,
        "remember": False,
        "recording": "off",
        "limit": None,
        "refreshMs": None,
        "refreshSteps": None,
        "refreshEpisode": False,
        "device": str(session.player.actor.device),
        "latent": "step",
    }
    return session.advance(command("configure", settings=settings | changes), now)


def test_preview_shows_the_action_that_will_be_played(session):
    state = configure(session)
    actions = []
    for i in range(10):
        assert state["q"] == [0, 0]
        actions.append(state["agent"])
        state = session.advance(command("step", action=None), i + 1)
        assert state["move"]["estimate"]["agent"] == actions[-1]
    assert set(actions) == {0, 1}
    assert configure(session, preview=False)["agent"] is None


def test_settings_are_validated_before_stepping(session):
    with pytest.raises(ValueError, match="configure"):
        session.advance(command("play"), 0)
    for invalid in (
        {"device": "missing"},
        {"rate": 0},
        {"videoFps": -1},
        {"refreshSteps": 0},
        {"refreshMs": 0},
        {"limit": -1},
        {"latent": [0.25]},
        {"latent": [11]},
        {"vsync": True},
    ):
        with pytest.raises(ValueError):
            configure(session, **invalid)
    configure(session)
    with pytest.raises(ValueError, match="action"):
        session.advance(command("step", action=2), 0)
    assert session.player.steps == 0


def test_paused_frames_and_review(session):
    pytest.importorskip("aiortc")
    pytest.importorskip("websockets")
    from scripts.play_web import packet, process

    hello = session.welcome("CartPole-v1")
    assert hello["devices"] == [str(session.player.actor.device)]
    assert hello["p"] == 0.1
    initial = configure(session)
    assert initial["history"] == []
    data = packet(initial, session.render(initial, 0))
    assert data[4 + int.from_bytes(data[:4], "little") :].startswith(b"\xff\xd8")
    pin = configure(session, latent=[], limit=1, remember=True)
    assert pin["q"] == initial["q"] and pin["mode"] == "constant"
    assert pin["limit"] == 1 and pin["step"] == 0
    assert session.render(pin, 0) is None

    def send(op, has_image, **fields):
        data, video = process(session, command(op, **fields))
        assert video is None
        end = 4 + int.from_bytes(data[:4], "little")
        assert data[end:].startswith(b"\xff\xd8") is has_image
        return json.loads(data[4:end])

    assert send("reset", True)["retained"]
    configure(session, latent=[], limit=1, remember=True, preview=False)
    step = send("step", True, action=0)
    assert step["done"] and step["move"]["truncated"] and not step["move"]["terminated"]
    assert step["q"] is None and step["move"]["estimate"] is None
    review = send("review", False)
    assert review["step"] == 1 and len(review["review"]) == 2
    np.testing.assert_allclose(review["review"][0], pin["q"], atol=1e-6)


def test_video_sampling_does_not_skip_steps_or_recordings(session):
    configure(session, recording="all")
    play = session.advance(command("play"), 1)
    assert session.render(play, 1) is not None
    session.advance(command("override", action=1), 1)
    session.advance(command("override", action=None), 1)
    assert session.advance(None, 1)["move"]["override"] == 1
    assert session.advance(None, 1.01) is None
    second = session.advance(None, 1.06)
    assert second["move"]["override"] is None
    assert session.render(second, 1.06) is None
    assert session.deadline == pytest.approx(1.10)
    third = session.advance(None, 1.3)
    assert third["step"] == len(session.player.recorder.saved) == 3
    assert session.render(third, 1.3) is not None
    assert session.deadline == pytest.approx(1.35)
    paused = session.advance(command("pause"), 1.31)
    assert paused["playback"] == "paused" and paused["step"] == 3
    assert session.render(paused, 1.31) is not None
    assert session.advance(None, 100) is None


def test_disconnect_stops_simulation_and_restores_history_without_held_keys(session):
    options = {"recording": "overrides", "refreshMs": 100, "remember": True}
    configure(session, **options)
    session.advance(command("reset"), 0)
    session.advance(command("turbo"), 0)
    session.advance(command("override", action=1), 0)
    session.advance(None, 0)
    session.detach()
    assert session.deadline == float("inf")
    with pytest.raises(ValueError):
        session.advance(None, 100)
    resumed = configure(session, 100, **options)
    assert resumed["playback"] == "paused" and resumed["retained"]
    assert len(resumed["history"]) == resumed["step"] == 1
    assert resumed["history"][0]["override"] == 1
    assert session.render(resumed, 100) is not None
    session.advance(command("play"), 100)
    assert session.advance(None, 100)["move"]["override"] is None
    assert len(session.player.recorder.saved) == 1


def test_policy_triggers_run_independently_across_resets(session, monkeypatch):
    initial = session.player.actor.snapshot
    requests = []

    def request():
        future = Future()
        requests.append(future)
        snapshot = initial._replace(
            snapshot=ActorSnapshot(3 + len(requests), initial.snapshot.actor)
        )
        future.set_result((snapshot, None))
        return future

    monkeypatch.setattr(session.source, "request", request)
    configure(session, refreshSteps=2, refreshEpisode=True, refreshMs=1000)
    step = command("step", action=None)
    assert session.advance(step, 0)["version"] == 3
    assert session.advance(command("reset"), 0.1)["version"] == 4
    second = session.advance(step, 0.2)
    assert second["move"]["version"] == 4 and second["version"] == 5
    assert session.advance(command("refresh"), 0.5)["version"] == 6
    assert session.advance(None, 0.9) is None
    assert session.advance(None, 1) is None
    update = session.advance(None, 1)
    assert update["ack"] is None and update["version"] == 7 and update["step"] == 1
    assert session.advance(step, 1.1)["version"] == 7


def test_disable_timer_discards_in_flight_policy(session, monkeypatch):
    pending = Future()
    monkeypatch.setattr(session.source, "request", lambda: pending)
    configure(session, refreshMs=50)
    session.advance(None, 0.05)
    session.advance(command("play"), 0.06)
    assert session.advance(None, 0.06)["step"] == 1
    configure(session, 0.07)
    initial = session.player.actor.snapshot
    pending.set_result(
        (initial._replace(snapshot=ActorSnapshot(5, initial.snapshot.actor)), None)
    )
    assert session.advance(None, 0.15)["version"] == 3


def test_video_keeps_only_the_latest_frame():
    pytest.importorskip("aiortc")
    pytest.importorskip("websockets")
    from scripts.play_web import Video

    async def stream():
        video = Video()
        for value in (10, 20, 30):
            video.offer(np.full((4, 4, 3), value, np.uint8))
        frame = await video.recv()
        np.testing.assert_array_equal(frame.to_ndarray(format="rgb24"), 30)
        assert frame.time_base.denominator == 90000
        video.stop()

    asyncio.run(stream())


def test_unresolved_browser_address_does_not_block_ice_or_steps(session, monkeypatch):
    rtc = pytest.importorskip("aiortc")
    pytest.importorskip("websockets")
    from aioice import ice
    from scripts.play_web import run
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    # Exercise ICE on loopback without depending on the machine's interfaces
    # or letting the test send multicast DNS queries to the local network.
    monkeypatch.setattr(ice, "get_host_addresses", lambda **_: ["127.0.0.1"])
    configure(session)

    async def negotiate():
        resolving = asyncio.Event()
        release = asyncio.Event()
        connected = asyncio.Event()

        async def resolve(name):
            resolving.set()
            await release.wait()

        async def resolver(subscriber):
            return SimpleNamespace(resolve=resolve)

        monkeypatch.setattr(ice, "get_or_create_mdns_protocol", resolver)
        peer = rtc.RTCPeerConnection(rtc.RTCConfiguration(iceServers=[]))

        @peer.on("connectionstatechange")
        def changed():
            if peer.connectionState == "connected":
                connected.set()

        async with serve(lambda ws: run(ws, session, []), "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}", proxy=None) as ws:
                try:
                    peer.addTransceiver("video", direction="recvonly")
                    offer = await peer.createOffer()
                    await peer.setLocalDescription(offer)
                    await ws.send(command("offer", sdp=offer.sdp).model_dump_json())
                    host = "candidate:1 1 UDP 123 browser.local 12345 typ host"
                    for address in [host, None]:
                        await ws.send(
                            command("candidate", candidate=address).model_dump_json()
                        )
                    answer = json.loads(await ws.recv())
                    await resolving.wait()
                    await peer.setRemoteDescription(
                        rtc.RTCSessionDescription(sdp=answer["sdp"], type="answer")
                    )
                    await ws.send(command("step", action=0).model_dump_json())
                    packet = await ws.recv()
                    end = 4 + int.from_bytes(packet[:4], "little")
                    assert json.loads(packet[4:end])["step"] == 1
                    await connected.wait()
                finally:
                    release.set()
                    await peer.close()

    asyncio.run(asyncio.wait_for(negotiate(), timeout=6))

import socket
import struct
import sys
import threading
from types import ModuleType

import numpy as np
import pytest
from zoorkhaneh.collectors.stream import ExperienceStream, _read_exact
from zoorkhaneh.engine import replay
from zoorkhaneh.engine.replay_runtime import HeadReplay
from zoorkhaneh.engine.scheduler import stage_experience
from zoorkhaneh.experience import Message, Transition

from scripts import record


def test_wire_decode_and_ordered_close():
    r = HeadReplay(replay.flat_init(32, (1,), (), np.int32), seed=42)
    stream = 1
    frames = [(stream, np.array([v], dtype="<f4").tobytes(), edge, action, reward)
              for v, edge, action, reward in [(0, 0, 0, 0), (1, 3, 0, 2),
                                              (10, 2, 1, 3), (11, 3, 0, 4),
                                              (20, 0, 0, 0), (21, 3, 1, 5)]]
    stage_experience(r, [*frames, (stream, None, 0, 0, 0.0)])
    assert r.size == 0
    r.commit_staged()
    assert r.size == 4
    assert not r._heads
    snapshot = r.snapshot()
    edge = np.asarray(snapshot.edge)
    src = np.flatnonzero(edge & replay.LINK_BIT)
    dst = (src + 1) % len(edge)
    obs, act, reward = map(np.asarray, snapshot.storage)
    bootstrap = (edge[src] & replay.BOOTSTRAP_BIT) != 0
    assert sorted(zip(obs[src, 0], act[src], reward[src], bootstrap,
                      np.where(bootstrap, obs[dst, 0], 0))) == [
        (0, 0, 2, True, 1), (1, 1, 3, False, 0),
        (10, 0, 4, True, 11), (20, 1, 5, True, 21),
    ]


def test_tcp_sender_framing():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    received = []

    def server():
        with listener:
            conn, _ = listener.accept()
            with conn:
                conn.sendall(b"ZKEX\x01" + struct.pack("<H", 3) + b"env"
                             + struct.pack("<BII", 1, 2, 3))
                received.append(_read_exact(conn, 1 + 9 + 17))
                received.append(conn.recv(1))

    thread = threading.Thread(target=server, daemon=True)
    thread.start()
    with ExperienceStream(listener.getsockname(), "env", (2,), 3) as client:
        with pytest.raises(ValueError, match="first message"):
            client.send(Message([1, 2], Transition(1, 3, False)))
        client.send(Message([1, 2]))
        with pytest.raises(ValueError, match="invalid action"):
            client.send(Message([3, 4], Transition(3, 3, False)))
        client.send(Message([3, 4], Transition(2, -5, True)))
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert received == [b"\x01" + struct.pack("<ffBffBif", 1, 2, 0, 3, 4, 2, 2, -5), b""]


def test_recorder_streams_before_the_window_closes(monkeypatch):
    env = "MountainCar-v0"
    obs = np.array([[-1, 0], [-0.75, 0], [-0.5, 0], [-0.25, 0], [0, 0]], np.float32)
    expected = b"".join(
        [
            b"\x01",
            struct.pack("<ffB", *obs[0], 0),
            struct.pack("<ffBif", *obs[1], 3, 0, 1),
            struct.pack("<ffBif", *obs[2], 3, 1, 2),
            struct.pack("<ffB", *obs[2], 0),
            struct.pack("<ffBif", *obs[3], 2, 2, 3),
            struct.pack("<ffB", *obs[4], 0),
            struct.pack("<ffBif", *obs[0], 3, 0, 4),
        ]
    )
    received = []
    sent_while_playing = threading.Event()

    def play(_env, *, callback, **_options):
        callback((obs[0], {}), obs[1], 0, 1, False, False, {})
        callback(obs[1], obs[2], 1, 2, False, True, {})
        callback((obs[2], {}), obs[3], 2, 3, True, False, {})
        callback(obs[4], obs[0], 0, 4, False, False, {})
        assert sent_while_playing.wait(timeout=5)

    play_module = ModuleType("gymnasium.utils.play")
    play_module.play = play
    monkeypatch.setitem(sys.modules, play_module.__name__, play_module)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(5)
        host, port = listener.getsockname()

        def server():
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5)
                conn.sendall(
                    b"ZKEX\x01" + struct.pack("<H", len(env)) + env.encode()
                    + struct.pack("<BII", 1, 2, 3)
                )
                received.append(_read_exact(conn, len(expected)))
                sent_while_playing.set()
                received.append(conn.recv(1))

        argv = ["record", "--env", env, "--address", f"{host}:{port}"]
        monkeypatch.setattr(sys, "argv", argv)
        thread = threading.Thread(target=server, daemon=True)
        thread.start()
        record.main()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert received == [expected, b""]


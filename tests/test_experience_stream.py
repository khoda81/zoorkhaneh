import socket
import struct
import sys
import threading
from types import ModuleType

import numpy as np
import pytest
from scripts.run_rust import append_experience
from zoorkhaneh import replay_io
from zoorkhaneh.collectors.stream import ExperienceStream, _read_exact, archive_messages
from zoorkhaneh.engine import replay
from zoorkhaneh.engine.replay_runtime import HeadReplay
from zoorkhaneh.experience import Batch, Message, Transition

from scripts import record


def test_archive_messages_and_wire_decode():
    batch = Batch(
        np.array([[0], [1], [10], [20]], np.float32),
        np.array([0, 1, 0, 1], np.int32),
        np.array([2, 3, 4, 5], np.float32),
        np.array([True, False, True, True]),
        np.array([[1], [2], [11], [21]], np.float32),
    )
    r = HeadReplay(replay.flat_init(32, (1,), (), np.int32), seed=42)
    stream = 1
    frames = []
    for msg in archive_messages(batch):
        edge = msg.edge
        frames.append((stream, msg.observation.astype("<f4").tobytes(),
                       0 if edge is None else 2 if edge.is_terminal else 3,
                       0 if edge is None else int(edge.action),
                       0.0 if edge is None else float(edge.reward)))
    append_experience(r, [*frames, (stream, None, 0, 0, 0.0)])
    assert r.size == 4
    b = replay_io.export(r.snapshot())
    def rows(x):
        return sorted(zip(x.obs[:, 0], x.act, x.reward, x.bootstrap,
                          np.where(x.bootstrap, x.next_obs[:, 0], 0)))
    assert rows(b) == rows(batch)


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


@pytest.mark.parametrize("save_archive", [False, True])
def test_recorder_streams_before_the_window_closes(monkeypatch, tmp_path, save_archive):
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
    archive = tmp_path / "human.npz"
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
        if save_archive:
            argv += ["--output", str(archive)]
        monkeypatch.setattr(sys, "argv", argv)
        thread = threading.Thread(target=server, daemon=True)
        thread.start()
        record.main()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert received == [expected, b""]
    assert archive.exists() == save_archive
    if save_archive:
        batch = replay_io.load(archive, env)
        np.testing.assert_array_equal(batch.obs, obs[[0, 1, 2, 4]])
        np.testing.assert_array_equal(batch.next_obs, obs[[1, 2, 3, 0]])
        np.testing.assert_array_equal(batch.bootstrap, [True, True, False, True])

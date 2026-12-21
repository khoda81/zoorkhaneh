import socket
import struct
import threading

import jax
import numpy as np
import pytest
from zoorkhaneh.collectors.player import RecordedStep, Recorder
from zoorkhaneh.collectors.stream import ExperienceStream, _read_exact
from zoorkhaneh.engine import replay
from zoorkhaneh.engine.replay_runtime import HeadReplay
from zoorkhaneh.engine.scheduler import stage_experience
from zoorkhaneh.experience import Message, Transition
from zoorkhaneh.observation import ObservationCodec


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
    assert not r._writer._heads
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
    codec = ObservationCodec(jax.ShapeDtypeStruct((2,), np.float32))

    def server():
        with listener:
            conn, _ = listener.accept()
            with conn:
                conn.sendall(codec.header(3))
                received.append(_read_exact(conn, 1 + 9 + 17))
                received.append(conn.recv(1))

    thread = threading.Thread(target=server, daemon=True)
    thread.start()
    with ExperienceStream(listener.getsockname(), codec, 3) as client:
        with pytest.raises(ValueError, match="first message"):
            client.send(Message(np.array([1, 2], np.float32), Transition(1, 3, False)))
        client.send(Message(np.array([1, 2], np.float32)))
        with pytest.raises(ValueError, match="invalid action"):
            client.send(Message(np.array([3, 4], np.float32), Transition(3, 3, False)))
        client.send(Message(np.array([3, 4], np.float32), Transition(2, -5, True)))
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert received == [b"\x01" + struct.pack("<ffBffBif", 1, 2, 0, 3, 4, 2, 2, -5), b""]


def test_recorder_streams_before_close():
    codec = ObservationCodec(jax.ShapeDtypeStruct((2,), np.float32))
    obs = np.array([[-1, 0], [-.75, 0], [-.5, 0]], np.float32)
    expected = b"\x01" + struct.pack("<ffBffBifffBif", *obs[0], 0,
                                     *obs[1], 3, 0, 1., *obs[2], 2, 1, 2.)
    received = []
    delivered = threading.Event()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(5)

        def server():
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5)
                conn.sendall(codec.header(3))
                received.append(_read_exact(conn, len(expected)))
                delivered.set()
                received.append(conn.recv(1))

        thread = threading.Thread(target=server, daemon=True)
        thread.start()
        recorder = Recorder(lambda: ExperienceStream(listener.getsockname(), codec, 3, timeout=2), codec.nbytes)
        try:
            assert recorder.offer(RecordedStep(1, 0, obs[0], obs[1], 0, 1., False, False))
            assert recorder.offer(RecordedStep(1, 1, obs[1], obs[2], 1, 2., True, False))
            assert delivered.wait(5)
        finally:
            recorder.close()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert received == [expected, b""]


def test_equal_size_incompatible_schema_rejected():
    codec = ObservationCodec({"a": jax.ShapeDtypeStruct((4,), np.uint8)})
    other = ObservationCodec({"b": jax.ShapeDtypeStruct((), np.float32)})
    assert codec.nbytes == other.nbytes
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        received = []

        def server():
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5)
                conn.sendall(other.header(2))
                received.append(conn.recv(1))

        thread = threading.Thread(target=server, daemon=True)
        thread.start()
        with pytest.raises(ValueError, match="incompatible experience schema"):
            ExperienceStream(listener.getsockname(), codec, 2, timeout=2)
        thread.join(5)
    assert received == [b""]

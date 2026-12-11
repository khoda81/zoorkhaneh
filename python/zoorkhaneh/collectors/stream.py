"""Experience protocol v2: fixed-layout typed observations, int32 actions.

A TCP connection owns one logical stream. No peer identities or head indices.
"""

import socket
import struct
from typing import Self

import numpy as np

from ..experience import Message
from ..observation import MAX_BYTES, ObservationCodec


def _read_exact(sock: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("incomplete experience schema")
        data.extend(chunk)
    return bytes(data)


class ExperienceStream:
    def __init__(
        self, address: str | tuple[str, int], codec: ObservationCodec,
        num_actions: int, *, timeout: float | None = None,
    ):
        if isinstance(address, str):
            host, port = address.rsplit(":", 1)
            address = (host.strip("[]"), int(port))
        self._socket = socket.create_connection(address, timeout=timeout)
        try:
            if _read_exact(self._socket, 5) != b"ZKEX\x02":
                raise ValueError("unsupported experience protocol")
            length, = struct.unpack("<I", _read_exact(self._socket, 4))
            if not 0 < length <= MAX_BYTES:
                raise ValueError("invalid experience schema length")
            remote_schema = _read_exact(self._socket, length)
            actions, = struct.unpack("<I", _read_exact(self._socket, 4))
            if remote_schema != codec.schema or not 0 < actions < 2**31 or actions != num_actions:
                raise ValueError("incompatible experience schema")
            self.codec, self.num_actions = codec, actions
            self._started = False
            self._socket.sendall(b"\x01")
        except BaseException:
            self._socket.close()
            raise

    def send(self, message: Message) -> None:
        observation = self.codec.encode(message.observation)
        edge = message.edge
        if edge is None:
            payload = b"\x00"
        else:
            if not self._started:
                raise ValueError("first message must be Unlink")
            action = np.asarray(edge.action)
            if (action.ndim != 0 or not np.issubdtype(action.dtype, np.integer)
                    or not 0 <= int(action) < self.num_actions):
                raise ValueError("invalid action")
            reward = np.float32(edge.reward)
            if not np.isfinite(reward) or not isinstance(edge.is_terminal, (bool, np.bool_)):
                raise ValueError("invalid transition")
            payload = struct.pack("<Bif", 2 if edge.is_terminal else 3, int(action), reward)
        self._socket.sendall(observation + payload)
        self._started = True

    def close(self) -> None:
        self._socket.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_):
        self.close()


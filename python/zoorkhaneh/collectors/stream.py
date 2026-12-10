"""Experience protocol v1: little-endian float32 observations, int32 actions.

A TCP connection owns one logical stream. No peer identities or head indices.
"""

import socket
import struct
from collections.abc import Iterable
from typing import Self

import numpy as np

from ..experience import Batch, Message, Transition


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
        self, address: str | tuple[str, int], env: str, observation_shape: tuple[int, ...],
        num_actions: int | None = None,
    ):
        if isinstance(address, str):
            host, port = address.rsplit(":", 1)
            address = (host.strip("[]"), int(port))
        self._socket = socket.create_connection(address)
        try:
            if _read_exact(self._socket, 5) != b"ZKEX\x01":
                raise ValueError("unsupported experience protocol")
            length, = struct.unpack("<H", _read_exact(self._socket, 2))
            remote_env = _read_exact(self._socket, length).decode("utf-8")
            rank, = _read_exact(self._socket, 1)
            shape = struct.unpack(f"<{rank}I", _read_exact(self._socket, 4 * rank))
            actions, = struct.unpack("<I", _read_exact(self._socket, 4))
            if (remote_env != env or shape != observation_shape or actions < 1
                    or (num_actions is not None and actions != num_actions)):
                raise ValueError(
                    f"incompatible experience schema: {remote_env!r}, {shape}, {actions} actions"
                )
            self.shape, self.num_actions = shape, actions
            self._started = False
            self._socket.sendall(b"\x01")
        except BaseException:
            self._socket.close()
            raise

    def send(self, message: Message) -> None:
        observation = np.asarray(message.observation, dtype="<f4", order="C")
        if observation.shape != self.shape or not np.isfinite(observation).all():
            raise ValueError("invalid observation")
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
        self._socket.sendall(observation.tobytes() + payload)
        self._started = True

    def close(self) -> None:
        self._socket.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_):
        self.close()


def archive_messages(batch: Batch[np.ndarray]) -> Iterable[Message]:
    """Recover node/edge chains from the portable transition archive.

    Terminal successors are not used; the next source can serve as reset.
    Nonterminal discontinuities preserve the real successor and unlink.
    """
    yield Message(batch.obs[0])
    for i, (action, reward, bootstrap) in enumerate(zip(batch.act, batch.reward, batch.bootstrap)):
        last = i + 1 == len(batch.reward)
        if bootstrap:
            yield Message(batch.next_obs[i], Transition(action, reward, False))
            if not last and not np.array_equal(batch.next_obs[i], batch.obs[i + 1]):
                yield Message(batch.obs[i + 1])
        else:
            obs = np.zeros_like(batch.obs[i]) if last else batch.obs[i + 1]
            yield Message(obs, Transition(action, reward, True))

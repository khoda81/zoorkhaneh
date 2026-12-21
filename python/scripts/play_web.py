"""WebSocket control and reliable stills, with a droppable WebRTC track for live play."""

import asyncio
import json
import logging
import os
import secrets
from contextlib import ExitStack, suppress
from fractions import Fraction
from io import BytesIO
from time import monotonic, perf_counter
from typing import Literal

from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from aiortc.sdp import candidate_from_sdp
from av import VideoFrame
from PIL import Image
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State
from websockets.typing import Origin

from scripts.play_session import IceCandidate, Message, Offer, Session, commands

log = logging.getLogger(__name__)
# Retain paused simulations briefly for reloads and network interruptions.
# This is a resource reclamation deadline, never permission to keep stepping.
RESUME_SECONDS = 300


class Attach(Message):
    op: Literal["attach"]
    token: str | None


class Video(VideoStreamTrack):
    """Keep only the most recent unencoded frame, including when the encoder falls behind."""

    def __init__(self):
        super().__init__()
        self.frames = asyncio.Queue(maxsize=1)
        self.start = monotonic()

    def clear(self):
        if not self.frames.empty():
            self.frames.get_nowait()

    def offer(self, frame):
        self.clear()
        self.frames.put_nowait(frame)

    async def recv(self):
        pixels = await self.frames.get()
        frame = VideoFrame.from_ndarray(pixels, format="rgb24")
        frame.pts = int((monotonic() - self.start) * 90000)
        frame.time_base = Fraction(1, 90000)
        return frame


def packet(state, frame=None):
    """JSON byte count, metadata, then an optional reliable still image."""
    encoded = b""
    if frame is not None:
        start = perf_counter()
        file = BytesIO()
        Image.fromarray(frame).save(file, "JPEG", quality=90, subsampling=0)
        encoded = file.getvalue()
        state["encodeMs"] = (perf_counter() - start) * 1000
    meta = json.dumps(state, separators=(",", ":"), allow_nan=False).encode()
    return len(meta).to_bytes(4, "little") + meta + encoded


def process(session, command):
    now = monotonic()
    state = session.advance(command, now)
    if state is None:
        return None
    frame = session.render(state, now)
    if session.mode == "paused":
        return packet(state, frame), None
    return packet(state), frame


async def run(ws, session, ice):
    peer = RTCPeerConnection(RTCConfiguration(iceServers=ice))
    video = Video()
    incoming = asyncio.create_task(ws.recv())
    pending = loading = None
    gathering = set()
    try:
        while ws.state is State.OPEN:
            wake = [incoming, *gathering]
            if pending is not session.pending:
                pending = session.pending
                loading = None if pending is None else asyncio.wrap_future(pending)
            if loading is not None:
                wake.append(loading)
            delay = session.deadline - monotonic()
            ready, _ = await asyncio.wait(
                wake,
                timeout=None if delay == float("inf") else max(0, delay),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if ws.state is not State.OPEN:
                break
            for task in gathering & ready:
                gathering.remove(task)
                task.result()
            command = None
            if incoming.done():
                command = commands.validate_json(incoming.result())
                incoming = asyncio.create_task(ws.recv())
                if isinstance(command, Offer):
                    await peer.setRemoteDescription(
                        RTCSessionDescription(sdp=command.sdp, type="offer")
                    )
                    peer.addTrack(video)
                    await peer.setLocalDescription(await peer.createAnswer())
                    await ws.send(
                        json.dumps({"op": "answer", "sdp": peer.localDescription.sdp})
                    )
                    continue
                if isinstance(command, IceCandidate):
                    if peer.remoteDescription is None:
                        raise ValueError("ICE candidate before offer")
                    candidate = None
                    if command.candidate is not None:
                        candidate = candidate_from_sdp(
                            command.candidate.removeprefix("candidate:")
                        )
                        candidate.sdpMLineIndex = 0  # One video transceiver.
                    # Local name resolution must not hold up controls or other candidates.
                    gathering.add(asyncio.create_task(peer.addIceCandidate(candidate)))
                    continue
            # At most one outstanding mutation per session. Other sessions,
            # signaling and media encoding stay responsive during JAX or Gym work.
            result = await asyncio.to_thread(process, session, command)
            if result is None:
                continue
            payload, frame = result
            if session.mode == "paused":
                video.clear()
            elif frame is not None:
                video.offer(frame)
            await ws.send(payload)
    finally:
        session.detach()
        incoming.cancel()
        for task in gathering:
            task.cancel()
        for result in await asyncio.gather(*gathering, return_exceptions=True):
            if isinstance(result, BaseException) and not isinstance(
                result, asyncio.CancelledError
            ):
                log.error("ICE task failed during cleanup", exc_info=result)
        with suppress(asyncio.CancelledError, ConnectionClosed):
            await incoming
        await peer.close()


async def serve_dashboard(factory, source, args, env, devices):
    servers = json.loads(os.getenv("ZOORKHANEH_ICE_SERVERS", "[]"))
    ice = [RTCIceServer(**item) for item in servers]
    origins = [Origin("http://localhost:8090"), Origin("http://127.0.0.1:8090")]
    if args.origin:
        origins.append(Origin(args.origin))
    if args.host not in ("127.0.0.1", "::1", "localhost"):
        log.warning("Player is not bound to loopback; origin checking is not authentication")
    active = {}
    paused = {}
    loop = asyncio.get_running_loop()

    def create(stack):
        return Session(stack.enter_context(factory()), source, devices)

    def expire(token):
        _, stack, _ = paused.pop(token)
        loop.create_task(asyncio.to_thread(stack.close))

    async def handle(ws):
        stack = ExitStack()
        session = None
        token = None
        try:
            hello = Attach.model_validate_json(
                await asyncio.wait_for(ws.recv(), timeout=10)
            )
            # A reload can beat an in-flight Gym step to the server. Wait for
            # the closing owner to finish. A second live tab gets its own Gym.
            if hello.token in active:
                owner, released = active[hello.token]
                if owner.state is not State.OPEN:
                    await released.wait()
            previous = paused.pop(hello.token, None)
            if previous is None:
                session = await asyncio.to_thread(create, stack)
                token = secrets.token_urlsafe(32)
            else:
                token = hello.token
                session, stack, timer = previous
                timer.cancel()
            active[token] = ws, asyncio.Event()
            await ws.send(
                json.dumps(
                    dict(
                        op="welcome",
                        token=token,
                        resumed=previous is not None,
                        iceServers=servers,
                        **session.welcome(env),
                    )
                )
            )
            await run(ws, session, ice)
        except ConnectionClosed:
            pass
        except (ValueError, TimeoutError) as exc:
            log.warning("Player request/session failed", exc_info=True)
            session = None
            await ws.close(1008, str(exc).encode()[:120].decode(errors="ignore"))
        except Exception:
            log.exception("player session failed")
            session = None
            await ws.close(1011, "Player session failed")
        finally:
            if token is not None:
                _, released = active.pop(token)
                released.set()
            if session is not None and session.settings is not None:
                timer = loop.call_later(RESUME_SECONDS, expire, token)
                paused[token] = session, stack, timer
            else:
                await asyncio.to_thread(stack.close)

    try:
        async with serve(
            handle,
            args.host,
            args.port,
            compression=None,
            max_size=65536,
            origins=origins,
            ping_interval=5,
            ping_timeout=5,
        ) as server:
            log.info("Player WebSocket listening on %s; allowed origins=%s", server.sockets, origins)
            await server.serve_forever()
    finally:
        for _, stack, timer in paused.values():
            timer.cancel()
        await asyncio.gather(
            *(asyncio.to_thread(stack.close) for _, stack, _ in paused.values())
        )


def serve_player(*args):
    asyncio.run(serve_dashboard(*args))

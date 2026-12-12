"""One loopback dashboard connection owns one Gym session.

A request advances at most one step. The browser requests the next one after
drawing this one, so stalled or background clients cannot queue stale video.
"""

import json
from dataclasses import asdict
from io import BytesIO
from time import perf_counter
from typing import Annotated, Literal

from PIL import Image
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    TypeAdapter,
    ValidationError,
)
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve
from zoorkhaneh.collectors.player import Recording
from zoorkhaneh.config import LatentMode


class Command(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    preview: bool
    policy: Literal["hold", "live", "prefetch", "refresh"] = "hold"


class Step(Command):
    op: Literal["step"]
    override: NonNegativeInt | None
    recording: Recording


class Mode(Command):
    op: Literal["mode"]
    mode: LatentMode


class SetDevice(Command):
    op: Literal["device"]
    device: str


class SetLimit(Command):
    op: Literal["limit"]
    steps: PositiveInt | None


class Pin(Command):
    op: Literal["pin"]
    index: NonNegativeInt
    value: float = Field(ge=-10, le=10)


class Reset(Command):
    op: Literal["reset"]
    remember: bool


class Inspect(Command):
    op: Literal["poll", "review"]


commands = TypeAdapter(
    Annotated[
        Step | Mode | SetDevice | SetLimit | Pin | Reset | Inspect,
        Field(discriminator="op"),
    ]
)


def packet(state, frame=None):
    """JSON byte count, metadata, then optional JPEG. Only the display is lossy."""
    encoded = b""
    if frame is not None:
        start = perf_counter()
        file = BytesIO()
        Image.fromarray(frame).save(file, "JPEG", quality=90, subsampling=0)
        encoded = file.getvalue()
        state["encodeMs"] = (perf_counter() - start) * 1000
    meta = json.dumps(state, separators=(",", ":"), allow_nan=False).encode()
    return len(meta).to_bytes(4, "little") + meta + encoded


def run(ws, player, source, args, env_id, keys, devices):
    actor = player.actor
    count = actor.snapshot.model.num_actions
    if any(count <= a for a in keys.values()):
        raise ValueError("key binding outside action space")
    fps = player.env.metadata.get("render_fps") or 30
    ws.send(
        json.dumps(
            {
                "env": env_id,
                "devices": list(devices),
                "defaultLimit": player.default_limit,
                "limitCeiling": player.limit_ceiling,
                "keys": keys,
                "actions": count,
                "gamma": actor.snapshot.snapshot.gamma,
                "fps": fps,
                "rate": args.fps if args.fps is not None else fps,
                "renderMode": args.render_mode,
                "vsync": args.vsync,
                "refreshSeconds": args.refresh_seconds,
                "recording": args.recording,
                "observationBytes": player.codec.nbytes,
            }
        )
    )
    observations = None
    done = False
    first = True
    pending = None
    policy_error = None
    for message in ws:
        cmd = commands.validate_json(message)
        state = {}
        if isinstance(cmd, Step):
            if done or (cmd.override is not None and count <= cmd.override):
                raise ValueError("invalid step")
            version = actor.snapshot.snapshot.version
            z = actor.z
            estimate, reward, terminal, truncated = player.advance(
                cmd.override, cmd.recording, evaluate=cmd.preview
            )
            done = bool(terminal or truncated)
            if observations is not None:
                observations.append(player.codec.copy(actor.observation))
            state["move"] = {
                "override": cmd.override,
                "reward": reward,
                "terminated": bool(terminal),
                "truncated": bool(truncated),
                "version": version,
                "z": z,
                "estimate": None if estimate is None else asdict(estimate),
            }
        elif isinstance(cmd, SetDevice):
            if cmd.device not in devices:
                raise ValueError("unavailable inference device")
            actor.move(devices[cmd.device])
        elif isinstance(cmd, SetLimit):
            player.set_limit(cmd.steps)
        elif isinstance(cmd, Reset):
            player.reset()
            done = False
            observations = (
                [player.codec.copy(actor.observation)] if cmd.remember else None
            )
        elif isinstance(cmd, Pin):
            if len(actor.z) <= cmd.index:
                raise ValueError("invalid coordinate")
            actor.pin(cmd.index, cmd.value)
        elif isinstance(cmd, Mode):
            actor.select(cmd.mode)
        # Re-evaluation uses exactly the policy and z displayed on request.
        if cmd.op == "review":
            if observations is None:
                raise ValueError("start an episode with review enabled first")
            state["review"] = actor.review(observations).tolist()
        elif cmd.policy == "hold":
            pending = None
        else:
            # Close the displayed decision before switching evaluators.
            # Timed playback never waits for I/O. Explicit refreshes and
            # episode boundaries can request a particular snapshot now.
            if cmd.policy == "refresh":
                pending = source.request()
            if pending is not None and (pending.done() or cmd.policy == "refresh"):
                snapshot, policy_error = pending.result()
                pending = None
                if snapshot is not actor.snapshot:
                    actor.load(snapshot)
            if cmd.policy == "prefetch" and pending is None:
                pending = source.request()
        state["error"] = policy_error
        q, ms = actor.prediction if cmd.preview and not done else (None, None)
        recorder = player.recorder
        state.update(
            device=str(actor.device),
            version=actor.snapshot.snapshot.version,
            mode=actor.mode,
            z=actor.z,
            q=None if q is None else q.tolist(),
            inferMs=ms,
            score=player.score,
            episode=player.episode,
            step=player.steps,
            limit=player.limit,
            done=done,
            recorder=recorder.status,
            dropped=recorder.dropped + recorder.failed,
            retained=observations is not None,
        )
        frame = None
        if first or isinstance(cmd, (Step, Reset)):
            start = perf_counter()
            frame = player.env.render()
            if frame is None:
                raise ValueError("environment did not return an rgb_array frame")
            state["renderMs"] = (perf_counter() - start) * 1000
        first = False
        ws.send(packet(state, frame))


def serve_player(session, source, args, env_id, keys, devices):
    def handle(ws):
        try:
            with session() as player:
                run(ws, player, source, args, env_id, keys, devices)
        except ConnectionClosed:
            pass
        except (ValidationError, ValueError) as exc:
            ws.close(1008, str(exc).encode()[:120].decode(errors="ignore"))

    with serve(
        handle,
        "127.0.0.1",
        8082,
        compression=None,
        max_size=4096,
        origins=["http://localhost:8090", "http://127.0.0.1:8090"],
    ) as server:
        print("Open http://localhost:8090/#player in the dashboard", flush=True)
        server.serve_forever()

"""One serialized simulation. Neither the video encoder nor a browser paint drives Gym."""

from dataclasses import asdict
from math import inf
from time import perf_counter
from typing import Annotated, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    TypeAdapter,
)
from zoorkhaneh.collectors.player import Recording
from zoorkhaneh.config import LatentMode, PositiveFinite


class Message(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, frozen=True
    )


class Settings(Message):
    rate: PositiveFinite
    videoFps: PositiveFinite
    autoReset: bool
    preview: bool
    recording: Recording
    remember: bool
    limit: PositiveInt | None
    refreshMs: Annotated[float, Field(ge=1)] | None
    refreshSteps: PositiveInt | None
    refreshEpisode: bool
    device: str
    latent: Literal["step", "episode"] | list[Annotated[float, Field(ge=-10, le=10)]]


class Configure(Message):
    op: Literal["configure"]
    settings: Settings


class Action(Message):
    op: Literal["step", "override"]
    action: NonNegativeInt | None


class Control(Message):
    op: Literal[
        "play", "turbo", "pause", "reset", "review", "refresh", "resample", "clear"
    ]


class Offer(Message):
    op: Literal["offer"]
    sdp: str


class IceCandidate(Message):
    op: Literal["candidate"]
    candidate: Annotated[str, Field(pattern=r"^candidate:\S+ ")] | None


commands = TypeAdapter(
    Annotated[
        Configure | Action | Control | Offer | IceCandidate, Field(discriminator="op")
    ]
)


def _next_tick(due, now, rate):
    # Keep the cadence through timer jitter. After a stall, start a new
    # interval instead of doing a burst of catch-up work.
    period = 1 / rate
    target = due + period
    return target if now < target else now + period


class Session:
    def __init__(self, player, source, devices):
        self.player = player
        self.source = source
        self.devices = devices
        self.settings: Settings | None = None
        self.observations = None
        self.history = []
        self.error = None
        self.steps_since_refresh = 0
        self.detach()

    @property
    def done(self):
        return bool(
            self.history
            and (self.history[-1]["terminated"] or self.history[-1]["truncated"])
        )

    def pause(self):
        self.mode = "paused"
        self.override = self.tap = None
        self.next_step = self.next_video = inf

    def detach(self):
        self.pause()
        self.pending = None
        self.next_policy = inf
        self.attached = False

    def welcome(self, env):
        player = self.player
        actor = player.actor
        return {
            "env": env,
            "devices": list(self.devices),
            "defaultLimit": player.default_limit,
            "limitCeiling": player.limit_ceiling,
            "actions": actor.snapshot.model.num_actions,
            "p": actor.snapshot.snapshot.actor.p,
            "fps": player.env.metadata.get("render_fps") or 30,
            "latentDim": len(actor.z),
            "observationBytes": player.codec.nbytes,
        }

    @property
    def deadline(self):
        return (
            self.next_step
            if self.pending is not None
            else min(self.next_step, self.next_policy)
        )

    @property
    def _active_settings(self) -> Settings:
        # advance() requires a successful configuration before playback.
        assert self.settings is not None
        return self.settings

    def _arm_policy(self, now):
        ms = self._active_settings.refreshMs
        self.next_policy = inf if ms is None else now + ms / 1000

    def configure(self, settings: Settings, now):
        player = self.player
        actor = player.actor
        old = self.settings
        if settings.device not in self.devices:
            raise ValueError("unavailable inference device")
        latent = settings.latent
        if isinstance(latent, list) and len(latent) != len(actor.z):
            raise ValueError("incorrect latent dimensions")
        player.set_limit(settings.limit)
        device = self.devices[settings.device]
        if actor.device != device:
            actor.move(device)
        if old is None or old.latent != latent:
            if isinstance(latent, list):
                for i, value in enumerate(latent):
                    actor.pin(i, value)
            elif actor.mode != latent:
                actor.select(LatentMode(latent))
        self.settings = settings
        if old is None or not self.attached or old.refreshMs != settings.refreshMs:
            self.pending = None
            self._arm_policy(now)
        if old is None or old.refreshSteps != settings.refreshSteps:
            self.steps_since_refresh = 0
        if old is not None and self.mode != "paused":
            if self.done and not settings.autoReset:
                self.pause()
            elif old.rate != settings.rate:
                self.next_step = now
            if old.videoFps != settings.videoFps:
                self.next_video = now

    def _adopt(self, future):
        snapshot, self.error = future.result()
        if snapshot is not self.player.actor.snapshot:
            self.player.actor.load(snapshot)
        self.pending = None

    def _refresh(self):
        # Boundary triggers wait. An interval refresh overlaps playback and is
        # only adopted between complete (choice, successor, bootstrap) edges.
        self._adopt(self.source.request())

    def _reset(self):
        settings = self._active_settings
        self.player.reset()
        self.history.clear()
        self.observations = (
            [self.player.codec.copy(self.player.actor.observation)]
            if settings.remember
            else None
        )
        if settings.refreshEpisode:
            self._refresh()

    def _step(self, action):
        settings = self._active_settings
        if self.done:
            if settings.autoReset:
                self._reset()
            return None
        actor = self.player.actor
        version, z = actor.snapshot.snapshot.version, actor.z
        estimate, reward, terminated, truncated = self.player.advance(
            action, settings.recording, evaluate=settings.preview
        )
        move = {
            "override": action,
            "reward": reward,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "version": version,
            "z": z,
            "estimate": None if estimate is None else asdict(estimate),
        }
        self.history.append(move)
        if self.observations is not None:
            self.observations.append(self.player.codec.copy(actor.observation))
        if settings.refreshSteps is not None:
            self.steps_since_refresh += 1
            if settings.refreshSteps <= self.steps_since_refresh:
                self.steps_since_refresh = 0
                self._refresh()
        if self.done and not settings.autoReset:
            self.pause()
        return move

    def advance(self, command, now):
        """Apply one command or due timer. At most one Gym step per call."""
        op = command.op if command is not None else None
        if not self.attached and op != "configure":
            raise ValueError("configure the session first")
        player = self.player
        actor = player.actor
        state = {"ack": op}
        if (
            isinstance(command, Action)
            and command.action is not None
            and actor.snapshot.model.num_actions <= command.action
        ):
            raise ValueError("invalid action")
        if op == "configure":
            self.configure(command.settings, now)
            if not self.attached:
                state["history"] = self.history
                self.attached = True
        elif op in ("play", "turbo"):
            if not self.done or self._active_settings.autoReset:
                self.mode = op
                self.next_step = self.next_video = now
        elif op == "pause":
            self.pause()
        elif op == "override":
            self.override = command.action
            if command.action is not None:
                self.tap = command.action
            return None
        elif op == "clear":
            self.override = self.tap = None
            return None
        elif op == "reset":
            self.pause()
            self._reset()
        elif op == "refresh":
            self._refresh()
        elif op == "resample":
            if actor.mode != LatentMode.CONSTANT:
                actor.select(actor.mode)
        elif op == "review":
            if self.observations is None or self.mode != "paused" or not self.history:
                raise ValueError("review requires a paused episode retained from reset")
            state["review"] = actor.review(self.observations).tolist()
        elif op == "step":
            self.pause()
            move = self._step(command.action)
            if move:
                state["move"] = move
        elif command is None:
            changed = False
            if self.next_step <= now:
                self.next_step = (
                    now
                    if self.mode == "turbo"
                    else _next_tick(self.next_step, now, self._active_settings.rate)
                )
                move = self._step(
                    self.override if self.override is not None else self.tap
                )
                self.tap = None
                if move:
                    state["move"] = move
                changed = True
            if self.pending is not None and self.pending.done():
                self._adopt(self.pending)
                changed = True
            if self.pending is None and self.next_policy <= now:
                self.pending = self.source.request()
                self._arm_policy(now)
            if not changed:
                return None
        else:
            raise ValueError("unexpected command")

        q, ms = (
            actor.prediction
            if self._active_settings.preview and not self.done
            else (None, None)
        )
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
            done=self.done,
            recorder=player.recorder.status,
            dropped=player.recorder.dropped + player.recorder.failed,
            retained=self.observations is not None,
            error=self.error,
            playback=self.mode,
        )
        return state

    def render(self, state, now):
        if self.mode == "paused":
            if (
                "history" not in state
                and "move" not in state
                and state["ack"] not in ("step", "reset", "pause")
                and not (state["ack"] == "configure" and self.done)
            ):
                return None
        elif now < self.next_video:
            return None
        else:
            self.next_video = _next_tick(
                self.next_video, now, self._active_settings.videoFps
            )
        start = perf_counter()
        frame = self.player.env.render()
        if frame is None:
            raise ValueError("environment did not return an rgb_array frame")
        state["renderMs"] = (perf_counter() - start) * 1000
        # Some environments reuse their surface while the encoder is still reading it.
        return (
            np.ascontiguousarray(frame)
            if self.mode == "paused"
            else np.array(frame, copy=True)
        )

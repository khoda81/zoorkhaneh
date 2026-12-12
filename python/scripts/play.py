"""Interactive autonomous play, human overrides, and live experience capture."""

import json
import os
from contextlib import contextmanager
from dataclasses import field
from http.client import HTTPException
from math import inf
from pathlib import Path
from threading import Event, Lock, Thread
from time import sleep
from typing import Annotated, Literal
from zipfile import BadZipFile

import tyro
from pydantic import BeforeValidator, NonNegativeFloat, NonNegativeInt
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import (
    CONFIG,
    Device,
    LatentMode,
    Probability,
    Seed,
    parse_config,
)


def parse_keys(value):
    return json.loads(value) if isinstance(value, str) else value


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class PlayConfig:
    actor_path: str | None = None
    policy_url: str | None = None
    address: str = "127.0.0.1:8081"
    # Optional override; checked against the actor's spaces.
    env: str | None = None

    # JSON object mapping keys or chords to action indices. Empty uses the environment defaults.
    keys: Annotated[
        dict[str, NonNegativeInt],
        BeforeValidator(parse_keys),
        tyro.conf.arg(constructor=str),
    ] = field(default_factory=dict)
    # Zero pauses playback, inf runs uncapped. Omit for the environment's rate.
    fps: NonNegativeFloat | None = None
    # Serve the dashboard player on loopback instead of opening a desktop window.
    web: bool = False
    device: Device = "cpu"
    # NOTE: Fine for now, but later we should store this as a boolean per transition group. For now we have two groups:
    # NOTE: 1. Human overrides
    # NOTE: 2. Agent defaults
    # NOTE: And our 3 modes are: {off: [False, False], all: [True, True], overrides: [True, False]}
    recording: Literal["off", "all", "overrides"] = "off"
    # When to draw z. Constant starts at zero and can be set with the slider.
    latent_mode: tyro.conf.EnumChoicesFromValues[LatentMode] = LatentMode.EPISODE
    # Training discount for legacy snapshots that omit it.
    gamma: Probability | None = None

    seed: Seed | None = None

    def __post_init__(self):
        if self.actor_path is not None and self.policy_url is not None:
            raise ValueError("choose either --actor-path or --policy-url")
        if any(not chord.strip() for chord in self.keys):
            raise ValueError("key bindings must have nonempty chords")


DEFAULT_KEYS = {
    "CartPole-v1": {"a": 0, "d": 1},
    "MountainCar-v0": {"a": 0, "s": 1, "d": 2},
    "Acrobot-v1": {"a": 0, "s": 1, "d": 2},
    "LunarLander-v3": {"s": 0, "a": 1, "w": 2, "d": 3},
    "CarRacing-v3": {"s": 4, "a": 1, "d": 2, "w": 3, "q": 0},
    "CarRacingCNN-v3": {"s": 4, "a": 1, "d": 2, "w": 3, "q": 0},
}
RESERVED = {"return", "space", "escape", "f1", "f2", "f3", "f4"}


def key_mapping(env_id, args, pygame, space):
    raw = args.keys or DEFAULT_KEYS.get(env_id.split(":")[-1], {})
    mapping = {}
    for chord, action in raw.items():
        parts = [p.strip().lower() for p in chord.split("+")]
        # Accept the old compact chord notation (e.g. wa) too.
        if len(parts) == 1 and 1 < len(parts[0]) and parts[0].isalpha():
            try:
                pygame.key.key_code(parts[0])
            except ValueError:
                parts = list(parts[0])
        keys = frozenset(pygame.key.name(pygame.key.key_code(p)) for p in parts)
        if not keys or keys & RESERVED:
            raise ValueError(f"invalid or reserved action keys: {chord!r}")
        if keys in mapping or not space.contains(action):
            raise ValueError(f"duplicate chord or invalid action: {chord!r}: {action}")
        mapping[keys] = action
    return mapping


class PolicySource:
    """One latest compatible CPU snapshot; refresh never blocks the window."""

    def __init__(self, load, initial, interval, env_override=None):
        self._load = load
        self._latest = initial
        self._interval = interval
        self._env_override = env_override
        self._lock = Lock()
        self._stop = Event()
        self._error = None
        self._thread = Thread(target=self._run, name="policy-refresh", daemon=True)
        self._thread.start()

    def latest(self):
        if not self._thread.is_alive():
            raise RuntimeError("policy refresh worker stopped unexpectedly")
        with self._lock:
            return self._latest, self._error

    def close(self):
        self._stop.set()
        # An HTTP request may still be in flight; the worker owns no env state.
        self._thread.join(timeout=0.2)

    def _run(self):
        while not self._stop.wait(self._interval):
            try:
                new = self._load()
                with self._lock:
                    if new is not None:
                        if (
                            self._env_override is None and new.env != self._latest.env
                        ) or not new.model.compatible(self._latest.model):
                            raise ValueError(
                                "policy environment or architecture changed; restart player"
                            )
                        if (
                            self._env_override is not None
                            and new.env != self._latest.env
                        ):
                            from zoorkhaneh.model import actor_environment

                            actor_environment(new.env, self._env_override)
                        if new.snapshot.gamma != self._latest.snapshot.gamma:
                            raise ValueError("policy discount changed; restart player")
                        self._latest = new
                    self._error = None
            except (
                OSError,
                HTTPException,
                EOFError,
                BadZipFile,
                ValueError,
                ImportError,
                KeyError,
            ) as exc:
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"


class Player:
    """One owner for Gym, its actor, and the ordered recording stream."""

    def __init__(self, env, actor, codec, recorder):
        self.env = env
        self.actor = actor
        self.codec = codec
        self.recorder = recorder
        self.episode = 1
        self.steps = 0
        self.score = 0.0
        self.last_return = None

    def reset(self):
        # Break recording linkage even for a manual reset halfway through a run.
        self.actor.reset(self.prepare(self.env.reset()[0]))
        self.episode += 1
        self.steps = 0
        self.score = 0.0

    def prepare(self, raw):
        return self.codec.normalize(self.actor.snapshot.model.prepare_observation(raw))

    def advance(self, override, recording, *, evaluate=True):
        from zoorkhaneh.collectors.player import RecordedStep

        actor = self.actor
        choice = actor.choose(override) if evaluate or override is None else None
        action = choice.action if choice is not None else override
        capture = recording.includes(override is not None)
        previous = self.codec.copy(actor.observation) if capture else None
        raw, r, terminal, truncated, _ = self.env.step(action)
        reward = float(r)
        successor = self.prepare(raw)
        if capture:
            self.recorder.offer(
                RecordedStep(
                    self.episode,
                    self.steps,
                    previous,
                    self.codec.copy(successor),
                    action,
                    reward,
                    bool(terminal),
                    bool(truncated),
                )
            )
        self.steps += 1
        self.score += reward
        if terminal or truncated:
            self.last_return = self.score
            print(
                "terminal" if terminal else "truncate",
                f"return={self.score:+e}",
                flush=True,
            )
        if choice is None:
            actor.skip(successor, terminal or truncated)
            return None, reward, terminal, truncated
        move = actor.finish(choice, reward, successor, terminal, truncated)
        return move, reward, terminal, truncated

    def refresh(self, source):
        snapshot, error = source.latest()
        if snapshot is not self.actor.snapshot:
            self.actor.load(snapshot)
        return error


def main():
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    args = parse_config(PlayConfig)
    if args.web:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import gymnasium as gym
    import jax
    from zoorkhaneh import actor_io
    from zoorkhaneh.collectors.decision import Actor
    from zoorkhaneh.collectors.player import Recorder
    from zoorkhaneh.collectors.stream import ExperienceStream
    from zoorkhaneh.model import actor_environment
    from zoorkhaneh.observation import ObservationCodec
    from zoorkhaneh.rng import resolve_seed, spawn_seeds

    seed = resolve_seed(args.seed)
    print(f"seed={seed}", flush=True)
    env_seed, actor_seed = spawn_seeds(seed, 2)
    cpu = jax.devices("cpu")[0]
    devices = list(jax.devices("cpu"))
    try:
        devices.extend(jax.devices("gpu"))
    except RuntimeError:
        pass
    device = next((d for d in devices if d.platform == args.device), None)
    if device is None:
        raise ValueError(f"requested inference device is unavailable: {args.device}")

    path = Path(args.actor_path) if args.actor_path is not None else None
    url = args.policy_url or "http://127.0.0.1:8080/policy"
    stamp = None

    def load():
        nonlocal stamp
        if path is None:
            return actor_io.download(url, cpu, legacy_gamma=args.gamma)
        new_stamp = path.stat().st_mtime_ns
        if new_stamp == stamp:
            return None
        snapshot = actor_io.load(path, cpu, legacy_gamma=args.gamma)
        stamp = new_stamp
        return snapshot

    if path is not None:
        while not path.exists():
            sleep(0.25)
    initial = load()
    env_id = actor_environment(initial.env, args.env)

    source = PolicySource(load, initial, 1.0 if path is None else 0.25, args.env)

    @contextmanager
    def session():
        env = gym.make(env_id, render_mode="rgb_array")
        try:
            current, _ = source.latest()
            current.model.validate_environment(env)
            codec = ObservationCodec(current.model.storage_spec())
            obs = codec.normalize(
                current.model.prepare_observation(env.reset(seed=env_seed)[0])
            )
            actor = Actor(current, device, actor_seed, obs, args.latent_mode)
            recorder = Recorder(
                lambda: ExperienceStream(
                    args.address, codec, current.model.num_actions, timeout=2
                ),
                codec.nbytes,
            )
            try:
                yield Player(env, actor, codec, recorder)
            finally:
                recorder.close()
        finally:
            env.close()

    try:
        if args.web:
            from scripts.play_web import serve_player

            serve_player(
                session,
                source,
                args,
                env_id,
                args.keys or DEFAULT_KEYS.get(env_id.split(":")[-1], {}),
            )
        else:
            with session() as player:
                desktop(player, source, devices, args, env_id)
    except KeyboardInterrupt:
        pass
    finally:
        source.close()


def desktop(player, source, devices, args, env_id):
    import pygame
    from zoorkhaneh.collectors.player import Input, Recording

    from scripts.play_ui import HUD

    actor = player.actor
    env = player.env
    pygame.init()
    try:
        pygame.display.set_mode((1120, 700), pygame.RESIZABLE, vsync=0)
        pygame.display.set_caption(f"Zoorkhaneh — {env_id}")
        pygame.key.set_repeat()
        hud = HUD(env_id, actor.snapshot.snapshot.gamma)
        clock = pygame.time.Clock()
        fps = env.metadata.get("render_fps") or 30
        if args.fps not in (None, 0, inf):
            fps = args.fps
        turbo = args.fps == inf
        controls = Input(
            key_mapping(env_id, args, pygame, env.action_space), args.fps == 0
        )
        recording = Recording(args.recording)
        last_move = None
        frame = env.render()
        running = True
        while running:
            for event in pygame.event.get():
                name = hud.handle(event, actor, controls)
                if event.type == pygame.QUIT or name == "escape":
                    running = False
                elif name == "space":
                    controls.paused = not controls.paused
                elif name == "f1":
                    recording = recording.toggle(Recording.ALL)
                elif name == "f2":
                    recording = recording.toggle(Recording.OVERRIDES)
                elif name == "f3":
                    actor.move(
                        devices[(devices.index(actor.device) + 1) % len(devices)]
                    )
                elif name == "f4":
                    turbo = not turbo
            if not running:
                break
            refresh_error = player.refresh(source)
            advance, override = controls.step()
            if advance:
                last_move, _, terminal, truncated = player.advance(override, recording)
                if terminal or truncated:
                    player.reset()
                frame = env.render()
            hud.draw(
                frame,
                actor,
                controls,
                player.episode,
                player.steps,
                player.score,
                player.last_return,
                last_move,
                clock.get_fps(),
                turbo,
                recording,
                player.recorder,
                refresh_error,
            )
            # Do not busy-spin when paused without a step request.
            clock.tick(0 if turbo and advance else fps)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()

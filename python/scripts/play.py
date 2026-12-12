"""Interactive autonomous play, human overrides, and live experience capture."""

import json
import os
from http.client import HTTPException
from pathlib import Path
from threading import Event, Lock, Thread
from time import sleep
from typing import Literal
from zipfile import BadZipFile

import tyro
from pydantic import PositiveInt
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import (
    CONFIG,
    Device,
    LatentMode,
    Probability,
    Seed,
    parse_config,
)


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class PlayConfig:
    actor_path: str | None = None
    policy_url: str | None = None
    address: str = "127.0.0.1:8081"
    # Optional override; checked against the actor's spaces.
    env: str | None = None

    keys: str | None = None
    fps: PositiveInt | None = None
    device: Device = "cpu"
    recording: Literal["off", "all", "overrides"] = "off"
    paused: bool = False
    # When to draw z. Constant starts at zero and can be set with the slider.
    latent_mode: tyro.conf.EnumChoicesFromValues[LatentMode] = LatentMode.EPISODE
    # Training discount for the last move's Bellman residual.
    gamma: Probability | None = None

    seed: Seed | None = None

    def __post_init__(self):
        if self.actor_path is not None and self.policy_url is not None:
            raise ValueError("choose either --actor-path or --policy-url")
        if self.keys is not None:
            mapping = json.loads(self.keys)
            if not isinstance(mapping, dict) or any(
                not isinstance(k, str) or not k.strip() or type(v) is not int
                for k, v in mapping.items()
            ):
                raise ValueError(
                    "--keys must map nonempty key names/chords to integer actions"
                )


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
    raw = (
        DEFAULT_KEYS.get(env_id.split(":")[-1], {})
        if args.keys is None
        else json.loads(args.keys)
    )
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


def main():
    # Set before any import of JAX, including imports through model modules.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    args = parse_config(PlayConfig)
    import gymnasium as gym
    import jax
    import pygame
    from zoorkhaneh import actor_io
    from zoorkhaneh.collectors.decision import Actor
    from zoorkhaneh.collectors.player import Input, RecordedStep, Recorder, Recording
    from zoorkhaneh.collectors.stream import ExperienceStream
    from zoorkhaneh.model import actor_environment
    from zoorkhaneh.observation import ObservationCodec
    from zoorkhaneh.rng import resolve_seed, spawn_seeds

    from scripts.play_ui import HUD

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
            return actor_io.download(url, cpu)
        new_stamp = path.stat().st_mtime_ns
        if new_stamp == stamp:
            return None
        snapshot = actor_io.load(path, cpu)
        stamp = new_stamp
        return snapshot

    if path is not None:
        while not path.exists():
            sleep(0.25)
    initial = load()
    env_id = actor_environment(initial.env, args.env)
    env = gym.make(env_id, render_mode="rgb_array")
    source = recorder = None
    try:
        initial.model.validate_environment(env)
        codec = ObservationCodec(initial.model.storage_spec())
        pygame.init()
        pygame.display.set_mode((1120, 700), pygame.RESIZABLE, vsync=0)
        pygame.display.set_caption(f"Zoorkhaneh — {env_id}")
        pygame.key.set_repeat()
        hud = HUD(env_id, args.gamma)
        clock = pygame.time.Clock()
        fps = args.fps or env.metadata.get("render_fps") or 30
        turbo = False
        controls = Input(
            key_mapping(env_id, args, pygame, env.action_space), args.paused
        )

        def prepare(raw):
            return codec.normalize(initial.model.prepare_observation(raw))

        obs = prepare(env.reset(seed=env_seed)[0])
        actor = Actor(initial, device, actor_seed, obs, args.latent_mode)
        frame = env.render()
        if frame is None:
            raise ValueError("environment did not return an rgb_array frame")
        source = PolicySource(load, initial, 1.0 if path is None else 0.25, args.env)
        num_actions = int(env.action_space.n)
        recorder = Recorder(
            lambda: ExperienceStream(args.address, codec, num_actions, timeout=2),
            codec.nbytes,
        )
        recording = Recording(args.recording)
        score = 0.0
        last_return = last_move = None
        index = episode_start = 0
        episode = 1
        running = True
        while running:
            for event in pygame.event.get():
                name = hud.handle(event, actor)
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.WINDOWFOCUSLOST:
                    controls.clear()
                elif event.type == pygame.KEYUP:
                    controls.key_up(pygame.key.name(event.key))
                elif event.type == pygame.KEYDOWN:
                    name = pygame.key.name(event.key)
                    if name in controls.held:
                        continue
                    controls.key_down(name)
                elif name == "return":
                    controls.actor_tap = True

                if name == "escape":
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
                elif name in ("f5", "f6", "f7") and not any(
                    name in chord for chord in controls.mapping
                ):
                    hud.adjust(name, actor)
            if not running:
                break
            snapshot, refresh_error = source.latest()
            if snapshot is not actor.snapshot:
                actor.load(snapshot)
            advance, override = controls.step()
            if advance:
                capture = recording.includes(override is not None)
                # Own the pre-step observation even if the environment reuses its arrays.
                previous = codec.copy(obs) if capture else None
                action = actor.choose(override)
                raw, reward, terminated, truncated, _ = env.step(action)
                obs = prepare(raw)
                reward = float(reward)
                score += reward
                if capture:
                    recorder.offer(
                        RecordedStep(
                            index,
                            previous,
                            codec.copy(obs),
                            action,
                            reward,
                            bool(terminated),
                            bool(truncated),
                        )
                    )
                last_move = actor.finish(
                    action, override is not None, reward, obs, terminated, truncated
                )
                index += 1
                if terminated or truncated:
                    last_return = score
                    print(
                        f"actor={actor.snapshot.snapshot.version} return={score:.2f} terminated={terminated} truncated={truncated}",
                        flush=True,
                    )
                    obs = prepare(env.reset()[0])
                    actor.reset(obs)
                    score = 0.0
                    episode += 1
                    episode_start = index
                frame = env.render()
            hud.draw(
                frame,
                actor,
                controls,
                episode,
                index - episode_start,
                score,
                last_return,
                last_move,
                clock.get_fps(),
                turbo,
                recording,
                recorder,
                refresh_error,
            )
            # Do not busy-spin when paused without a step request.
            clock.tick(0 if turbo and advance else fps)
    except KeyboardInterrupt:
        pass
    finally:
        if source is not None:
            source.close()
        if recorder is not None:
            recorder.close()
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()

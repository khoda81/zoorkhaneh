"""Interactive autonomous play, human overrides, and live experience capture."""

import json
import os
from contextlib import contextmanager
from dataclasses import field
from http.client import HTTPException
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
    # Initial inference device. Switch devices in the dashboard with F3.
    device: Device = "cpu"
    # Which transitions to send to replay at startup.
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


class PolicySource:
    """One latest compatible CPU snapshot; refresh never blocks a player session."""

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
        from gymnasium.wrappers import TimeLimit

        # Replace only the outer Gymnasium timeout. Inner task wrappers and
        # their termination rules still own any earlier end to the episode.
        self.default_limit = env.spec.max_episode_steps if env.spec else None
        self.env = env.env if isinstance(env, TimeLimit) else env
        self.limit_ceiling = self.env.spec.max_episode_steps if self.env.spec else None
        if self.limit_ceiling is not None and (
            self.default_limit is None or self.limit_ceiling < self.default_limit
        ):
            self.default_limit = self.limit_ceiling
        self.set_limit(None)
        self.actor = actor
        self.codec = codec
        self.recorder = recorder
        self.episode = 1
        self.steps = 0
        self.score = 0.0

    @property
    def limit(self):
        return self._limit

    def set_limit(self, steps: int | None):
        if steps is None:
            steps = self.default_limit
        if steps is not None and (
            steps < 1 or (self.limit_ceiling is not None and self.limit_ceiling < steps)
        ):
            raise ValueError("step limit outside the environment's range")
        self._limit = steps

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
        if self.limit is not None and self.limit <= self.steps + 1:
            truncated = True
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
            print(
                "terminal" if terminal else "truncate",
                f"return={self.score:+e}",
                flush=True,
            )
        estimate = actor.finish(choice, successor, terminal, truncated)
        return estimate, reward, terminal, truncated

    def refresh(self, source):
        snapshot, error = source.latest()
        if snapshot is not self.actor.snapshot:
            self.actor.load(snapshot)
        return error


def main():
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    args = parse_config(PlayConfig)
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

    from scripts.play_web import serve_player

    seed = resolve_seed(args.seed)
    print(f"seed={seed}", flush=True)
    env_seed, actor_seed = spawn_seeds(seed, 2)
    devices = list(jax.devices("cpu"))
    cpu = devices[0]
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
        serve_player(
            session,
            source,
            args,
            env_id,
            args.keys or DEFAULT_KEYS.get(env_id.split(":")[-1], {}),
            {str(d): d for d in devices},
        )
    except KeyboardInterrupt:
        pass
    finally:
        source.close()


if __name__ == "__main__":
    main()

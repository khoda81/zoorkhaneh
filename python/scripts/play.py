"""Interactive autonomous play, human overrides, and live experience capture."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPException
from itertools import count
from pathlib import Path
from threading import Lock
from time import sleep
from typing import Annotated, Literal

from pydantic import Field
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import CONFIG, LatentMode, Seed, parse_config
from zoorkhaneh.network import parse_address

log = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class PlayConfig:
    actor_path: str | None = None
    policy_url: str | None = None
    address: str = "127.0.0.1:8081"
    # Optional override; checked against the actor's spaces.
    env: str | None = None

    host: str = "127.0.0.1"
    port: Annotated[int, Field(ge=1, le=65535)] = 8082
    # Exact additional dashboard origin for remote access (not authentication).
    origin: str | None = None
    seed: Seed | None = None
    log_level: Literal["debug", "info", "warning", "error"] = "info"

    def __post_init__(self):
        parse_address(self.address)
        if self.actor_path is not None and self.policy_url is not None:
            raise ValueError("choose either --actor-path or --policy-url")


class PolicySource:
    """Share in-flight downloads, while each session decides when to adopt one."""

    def __init__(self, load, initial, env_override=None, *, path: Path | None = None):
        self._load = load
        self._latest = initial
        self._env_override = env_override
        self._lock = Lock()
        # Only a successfully validated snapshot may advance the accepted file identity.
        self._path = path
        self._accepted_stamp = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
        self._pending = None
        self._last_error = None

    def request(self):
        with self._lock:
            if self._pending is None or self._pending.done():
                self._pending = self._executor.submit(self._fetch)
            return self._pending

    def close(self):
        self._executor.shutdown(wait=False)

    def _fetch(self):
        try:
            stamp = None
            if self._path is not None:
                stat = self._path.stat()
                stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if stamp is not None and stamp == self._accepted_stamp:
                self._latest.model.verify_source()
                new = None
            else:
                new = self._load()
            if new is not None:
                if new.model != self._latest.model:
                    raise ValueError("policy architecture changed, restart player")
                if new.env != self._latest.env:
                    if self._env_override is None:
                        raise ValueError("policy environment changed, restart player")
                    from zoorkhaneh.model import actor_environment

                    actor_environment(new.env, self._env_override)
                if new.snapshot.gamma != self._latest.snapshot.gamma:
                    raise ValueError("policy discount changed, restart player")
                self._latest = new
                self._accepted_stamp = stamp
            if self._last_error is not None:
                log.info("Policy refresh recovered")
                self._last_error = None
            return self._latest, None
        except (
            OSError,
            HTTPException,
            EOFError,
            ValueError,
            ImportError,
            KeyError,
        ) as exc:
            error = (type(exc), str(exc))
            if error != self._last_error:
                log.exception("Policy refresh failed; retaining last valid policy")
                self._last_error = error
            return self._latest, f"{type(exc).__name__}: {exc}"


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


def main():
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    args = parse_config(PlayConfig)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log.info("Experience destination: %s", args.address)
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
    devices = list(jax.devices("cpu"))
    cpu = devices[0]
    try:
        devices.extend(jax.devices("gpu"))
    except RuntimeError:
        pass
    path = Path(args.actor_path) if args.actor_path is not None else None
    url = args.policy_url or "http://127.0.0.1:8080/policy"
    def load():
        if path is None:
            return actor_io.download(url, cpu)
        return actor_io.load(path, cpu)

    if path is not None:
        while not path.exists():
            sleep(1)
    initial = load()
    env_id = actor_environment(initial.env, args.env)

    source = PolicySource(load, initial, args.env, path=path)
    sessions = count()

    @contextmanager
    def session():
        env_seed, actor_seed = spawn_seeds(seed, 2, offset=next(sessions))
        env = gym.make(env_id, render_mode="rgb_array")
        try:
            current, error = source.request().result()
            if error:
                raise ValueError(error)
            current.model.validate_environment(env)
            codec = ObservationCodec(current.model.storage_spec())
            obs = codec.normalize(
                current.model.prepare_observation(env.reset(seed=env_seed)[0])
            )
            actor = Actor(current, cpu, actor_seed, obs, LatentMode.EPISODE)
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
            {str(d): d for d in devices},
        )
    except KeyboardInterrupt:
        pass
    finally:
        source.close()


if __name__ == "__main__":
    main()

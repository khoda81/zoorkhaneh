"""Interactive autonomous play, human overrides, and live experience capture."""

import json
import os
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter, sleep
from typing import Literal

from pydantic import PositiveInt
from pydantic.dataclasses import dataclass
from zoorkhaneh.config import CONFIG, Device, Seed, parse_config


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class PlayConfig:
    actor_path: str | None = None
    policy_url: str | None = None
    address: str = "127.0.0.1:8081"
    # Optional expected environment, checked against the actor's metadata.
    env: str | None = None
    keys: str | None = None
    fps: PositiveInt | None = None
    device: Device = "cpu"
    recording: Literal["off", "all", "overrides"] = "off"
    paused: bool = False
    sample: bool = False
    latent_per_episode: bool = False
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
                raise ValueError("--keys must map nonempty key names/chords to integer actions")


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
    raw = DEFAULT_KEYS.get(env_id.split(":")[-1], {}) if args.keys is None else json.loads(args.keys)
    mapping = {}
    for chord, action in raw.items():
        parts = [p.strip().lower() for p in chord.split("+")]
        # Accept the old compact chord notation (e.g. wa) too.
        if len(parts) == 1 and len(parts[0]) > 1 and parts[0].isalpha():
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
    def __init__(self, load, initial, interval):
        self._load = load
        self._latest = initial
        self._interval = interval
        self._lock = Lock()
        self._stop = Event()
        self._error = None
        self._thread = Thread(target=self._run, name="policy-refresh", daemon=True)
        self._thread.start()

    def latest(self):
        with self._lock:
            return self._latest, self._error

    def close(self):
        self._stop.set()
        # An HTTP request may still be in flight; the worker owns no env state.
        self._thread.join(timeout=.2)

    def _run(self):
        while not self._stop.wait(self._interval):
            try:
                new = self._load()
                with self._lock:
                    if new is not None:
                        if (new.env != self._latest.env or
                                not new.model.compatible(self._latest.model)):
                            raise ValueError("policy environment or architecture changed; restart player")
                        self._latest = new
                    self._error = None
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)


class Actor:
    """Explicit parameters and random keys, movable without resetting the env."""
    def __init__(self, jax, snapshot, device, seed, args):
        self.jax = jax
        policy = snapshot.model.build()
        self._greedy = jax.jit(policy.greedy)
        self._sample = jax.jit(policy.sample)
        self.args = args
        self.device = device
        with jax.default_device(device):
            self.key = jax.random.key(seed)
        self.episode_key = None
        self.load(snapshot)
        self.reset()

    def load(self, snapshot):
        self.params = self.jax.device_put(snapshot.snapshot.actor, self.device)
        self.snapshot = snapshot

    def reset(self):
        if self.args.latent_per_episode:
            self.key, self.episode_key = self.jax.random.split(self.key)

    def move(self, device):
        self.params, self.key, self.episode_key = self.jax.device_put(
            (self.params, self.key, self.episode_key), device)
        self.device = device

    def act(self, obs):
        import numpy as np
        x = self.jax.device_put(np.asarray(obs, np.float32), self.device)
        if self.args.latent_per_episode:
            return int(self._sample(self.params, x, self.episode_key))
        if self.args.sample:
            self.key, key = self.jax.random.split(self.key)
            return int(self._sample(self.params, x, key))
        return int(self._greedy(self.params, x))


def draw(pygame, frame, font, lines):
    screen = pygame.display.get_surface()
    width, height = screen.get_size()
    hud_height = min(height, 14 + len(lines) * (font.get_linesize() + 3))
    screen.fill((19, 24, 32))
    image = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
    iw, ih = image.get_size()
    scale = min(width / iw, max(1, height - hud_height) / ih)
    size = max(1, int(iw * scale)), max(1, int(ih * scale))
    screen.blit(pygame.transform.scale(image, size),
                ((width - size[0]) // 2, (height - hud_height - size[1]) // 2))
    y = height - hud_height + 7
    for line, color in lines:
        text = font.render(line, True, color)
        screen.blit(text, (10, y))
        y += font.get_linesize() + 3
    pygame.display.flip()


def main():
    # Set before any import of JAX, including imports through model modules.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    args = parse_config(PlayConfig)
    import gymnasium as gym
    import jax
    import numpy as np
    import pygame
    from zoorkhaneh import actor_io
    from zoorkhaneh.collectors.player import Input, RecordedStep, Recorder, Recording
    from zoorkhaneh.collectors.stream import ExperienceStream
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
            return actor_io.download(url, cpu)
        new_stamp = path.stat().st_mtime_ns
        if new_stamp == stamp:
            return None
        snapshot = actor_io.load(path, cpu)
        stamp = new_stamp
        return snapshot

    if path is not None:
        while not path.exists():
            sleep(.25)
    initial = load()
    if args.env is not None and args.env != initial.env:
        raise ValueError("--env does not match policy environment")
    env = gym.make(initial.env, render_mode="rgb_array")
    source = recorder = None
    try:
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise ValueError("player requires Box observations")
        if not isinstance(env.action_space, gym.spaces.Discrete) or env.action_space.start != 0:
            raise ValueError("player requires zero-based discrete actions")
        if (env.observation_space.shape != initial.model.obs_shape or
                env.action_space.n != initial.model.num_actions):
            raise ValueError("environment and policy spaces do not match")
        pygame.init()
        pygame.display.set_mode((800, 700), pygame.RESIZABLE, vsync=0)
        pygame.display.set_caption(f"Zoorkhaneh — {initial.env}")
        pygame.key.set_repeat()
        font = pygame.font.Font(None, 24)
        clock = pygame.time.Clock()
        fps = args.fps or env.metadata.get("render_fps") or 30
        turbo = False
        controls = Input(key_mapping(initial.env, args, pygame, env.action_space), args.paused)
        actor = Actor(jax, initial, device, actor_seed, args)
        obs, _ = env.reset(seed=env_seed)
        frame = env.render()
        if frame is None:
            raise ValueError("environment did not return an rgb_array frame")
        source = PolicySource(load, initial, 1.0 if path is None else .25)
        shape = env.observation_space.shape
        num_actions = int(env.action_space.n)
        recorder = Recorder(lambda: ExperienceStream(
            args.address, initial.env, shape, num_actions, timeout=2),
            int(np.prod(shape)) * 4)
        recording = Recording(args.recording)
        score = reward = 0.0
        last_return = None
        last_action = "—"
        latency = None
        index = 0
        running = True
        fg, muted, red = (232, 238, 246), (162, 177, 196), (250, 120, 120)
        while running:
            for event in pygame.event.get():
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
                    if name == "escape":
                        running = False
                    elif name == "space":
                        controls.paused = not controls.paused
                    elif name == "f1":
                        recording = recording.toggle(Recording.ALL)
                    elif name == "f2":
                        recording = recording.toggle(Recording.OVERRIDES)
                    elif name == "f3":
                        actor.move(devices[(devices.index(actor.device) + 1) % len(devices)])
                    elif name == "f4":
                        turbo = not turbo
            if not running:
                break
            snapshot, refresh_error = source.latest()
            if snapshot is not actor.snapshot:
                actor.load(snapshot)
            advance, override = controls.step()
            if advance:
                capture = recording.includes(override is not None)
                # Own the pre-step observation even if the environment reuses its arrays.
                previous = np.array(obs, dtype=np.float32, copy=True) if capture else None
                if override is None:
                    start = perf_counter()
                    action = actor.act(obs)
                    latency = (perf_counter() - start) * 1000
                    last_action = f"actor · {action}"
                else:
                    action = override
                    latency = None
                    last_action = f"human · {action}"
                obs, reward, terminated, truncated, _ = env.step(action)
                score += float(reward)
                if capture:
                    recorder.offer(RecordedStep(index, previous, np.array(obs, dtype=np.float32, copy=True),
                                                action, float(reward), bool(terminated), bool(truncated)))
                index += 1
                if terminated or truncated:
                    last_return = score
                    print(f"actor={actor.snapshot.snapshot.version} return={score:.2f} terminated={terminated} truncated={truncated}", flush=True)
                    obs, _ = env.reset()
                    actor.reset()
                    score = 0.0
                frame = env.render()
            status = "PAUSED" if controls.paused else "RUNNING"
            speed = "—" if latency is None else f"{latency:.2f} ms"
            rate = f"{clock.get_fps():.1f} FPS" + (" TURBO" if turbo else "")
            last = "—" if last_return is None else f"{last_return:.2f}"
            lines = [
                (f"{status}   |   Policy {actor.snapshot.snapshot.version}   |   {actor.device}   |   {speed}   |   {rate}", fg),
                (f"Action: {last_action}   |   Reward {reward:+.3f}   |   Return {score:.2f}   |   Last {last}", fg),
                (f"REC: {recording.value.upper()}   |   {recorder.status}   |   dropped {recorder.dropped + recorder.failed}", red if recording != Recording.OFF else muted),
                ("Space pause   Enter step/hold   F1 all   F2 overrides   F3 device   F4 turbo   Esc exit", muted),
            ]
            if refresh_error:
                lines.append((f"Policy refresh: {refresh_error}", red))
            draw(pygame, frame, font, lines)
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

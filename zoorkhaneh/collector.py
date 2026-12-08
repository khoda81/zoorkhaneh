"""CPU environments and batched inference; no learner or replay mutation."""
from dataclasses import dataclass
from threading import Lock
from queue import Full

import gymnasium as gym
import jax
import numpy as np

from . import replay, rmrl


@dataclass(frozen=True)
class ActionSpace:
    dim: int
    discrete: bool
    low: object = None
    high: object = None

    @classmethod
    def from_env(cls, env):
        space = env.action_space
        if isinstance(space, gym.spaces.Discrete) and space.start == 0:
            return cls(int(space.n), True)
        if (isinstance(space, gym.spaces.Box) and len(space.shape) == 1
                and np.isfinite(space.low).all() and np.isfinite(space.high).all()
                and np.all(space.high > space.low)):
            return cls(space.shape[0], False, space.low, space.high)
        raise ValueError("expected zero-based Discrete or bounded flat Box actions")

    def native(self, a):
        if self.discrete:
            return int(a)
        return (self.low + (np.clip(a, -1., 1.) + 1.) *
                (self.high - self.low) / 2).astype(self.low.dtype)

    def random(self, rng, count):
        if self.discrete:
            return rng.integers(self.dim, size=count, dtype=np.int32)
        return rng.uniform(-1, 1, (count, self.dim)).astype(np.float32)


class Mailbox:
    """Immutable versioned actor snapshots, latest-only. No waiting for new weights."""
    def __init__(self, value):
        self._value = value
        self._lock = Lock()

    def get(self):
        with self._lock:
            return self._value

    def publish(self, value):
        with self._lock:
            self._value = value


def cpu_snapshot(actor, cpu):
    """Run in publisher thread. Device-to-host readiness is not a learner wait."""
    return jax.tree.map(lambda x: jax.device_put(np.asarray(x), cpu), actor)


def _put(queue, value, stop):
    while not stop.is_set():
        try:
            queue.put(value, timeout=.05)
            return True
        except Full:
            pass
    return False


def collect(envs, initial_obs, actions, model, mailbox, queue, stop,
            *, steps, warmup, epsilon, chunk, seed, cpu, events):
    """Single CPU owner of environment lanes. Queue entries own their arrays."""
    rng = np.random.default_rng(seed)
    obs = initial_obs.copy()
    lanes = len(envs)
    collected = 0
    key = jax.device_put(jax.random.key(seed + 1), cpu)
    infer = jax.jit(lambda actor, s, k: rmrl.draw(model, actor, s, k)[0])
    returns = np.zeros(lanes, np.float64)
    lengths = np.zeros(lanes, np.int64)
    with jax.default_device(cpu):
        while collected < steps and not stop.is_set():
            version, actor = mailbox.get()
            rows = []
            for _ in range(chunk):
                if collected >= steps or stop.is_set():
                    break
                key, sub = jax.random.split(key)
                if collected < warmup:
                    a = actions.random(rng, lanes)
                else:
                    a = np.array(infer(actor, jax.device_put(obs, cpu), sub))
                    explore = rng.random(lanes) < epsilon
                    a[explore] = actions.random(rng, lanes)[explore]
                next_obs, reset_obs, rewards, terminal, truncation = [], [], [], [], []
                for i, env in enumerate(envs):
                    sn, r, term, trunc, _ = env.step(actions.native(a[i]))
                    sn = np.array(sn, dtype=np.float32, copy=True)
                    next_obs.append(sn)
                    rewards.append(r)
                    terminal.append(term)
                    truncation.append(trunc)
                    returns[i] += r
                    lengths[i] += 1
                    if term or trunc:
                        events.put((collected + i + 1, version, float(returns[i]),
                                    int(lengths[i]), bool(term), bool(trunc)))
                        returns[i], lengths[i] = 0., 0
                        sn = np.array(env.reset()[0], dtype=np.float32, copy=True)
                    reset_obs.append(sn)
                obs = np.stack(reset_obs)
                rows.append(replay.Step(a, np.asarray(rewards, np.float32),
                                        np.stack(next_obs), np.asarray(terminal, bool),
                                        np.asarray(truncation, bool), obs))
                collected += lanes
            if rows:
                batch = replay.Step(*(np.stack(xs) for xs in zip(*rows)))
                if not _put(queue, (version, batch), stop):
                    break
    return collected


def evaluate(env_id, model, actions, actor, cpu, episodes, seed):
    """Independent CPU evaluation of an immutable published actor."""
    env = gym.make(env_id)
    try:
        with jax.default_device(cpu):
            sample = jax.jit(lambda s, k: rmrl.draw(model, actor, s, k)[0])
            greedy = jax.jit(lambda s: rmrl.greedy(model, actor, s))
            key = jax.device_put(jax.random.key(seed), cpu)
            result = {}
            for mode in ("sample", "actor"):
                scores = []
                terminated = truncated = 0
                for episode in range(episodes):
                    s, _ = env.reset(seed=seed + episode)
                    total = 0.
                    while True:
                        x = jax.device_put(np.asarray(s, np.float32)[None], cpu)
                        key, sub = jax.random.split(key)
                        a = sample(x, sub) if mode == "sample" else greedy(x)
                        s, r, term, trunc, _ = env.step(actions.native(np.asarray(a)[0]))
                        total += r
                        if term or trunc:
                            terminated += int(term)
                            truncated += int(trunc)
                            break
                    scores.append(total)
                result[f"eval/{mode}_terminated"] = terminated
                result[f"eval/{mode}_truncated"] = truncated
                result[f"eval/{mode}_returns"] = scores
                result[f"eval/{mode}_mean_return"] = float(np.mean(scores))
            return result
    finally:
        env.close()

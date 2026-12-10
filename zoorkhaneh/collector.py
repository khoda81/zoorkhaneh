"""CPU environments and batched inference; no learner or replay mutation."""

from collections.abc import Sequence
from queue import Full, Queue, SimpleQueue
from threading import Event, Lock
from typing import NamedTuple, SupportsInt, cast

import gymnasium as gym
import jax
import numpy as np
from numpy.typing import ArrayLike

from . import replay
from .algorithms.discrete import DiscretePolicy, Parameters
from .rng import spawn_seeds


class ActionSpace:
    def __init__(self, space: gym.Space) -> None:
        assert isinstance(space, (gym.spaces.Discrete, gym.spaces.Box))
        if isinstance(space, gym.spaces.Discrete):
            assert space.start == 0, "actions index the value vector directly"
        else:
            assert len(space.shape) == 1, "continuous actions must be flat"
            assert np.isfinite(space.low).all()
            assert np.isfinite(space.high).all()
            assert np.all(space.low < space.high), "normalization requires nonzero action ranges"
        self._space = space

    @property
    def dim(self) -> int:
        space = self._space
        return (
            int(space.n) if isinstance(space, gym.spaces.Discrete) else space.shape[0]
        )

    @property
    def discrete(self) -> bool:
        return isinstance(self._space, gym.spaces.Discrete)

    def native(self, action: ArrayLike) -> int | np.ndarray:
        space = self._space
        if isinstance(space, gym.spaces.Discrete):
            return int(cast(SupportsInt, action))
        return (
            space.low
            + (np.clip(action, -1.0, 1.0) + 1.0) * (space.high - space.low) / 2
        ).astype(space.dtype)

    def normalize(self, action: ArrayLike) -> np.int32 | np.ndarray:
        space = self._space
        if isinstance(space, gym.spaces.Discrete):
            return np.int32(cast(SupportsInt, action))
        return np.clip(
            2 * (np.asarray(action) - space.low) / (space.high - space.low) - 1, -1, 1
        ).astype(np.float32)


class ActorSnapshot(NamedTuple):
    version: int
    actor: Parameters


class ExperienceChunk(NamedTuple):
    actor_version: int
    steps: replay.Step[np.ndarray]


class EpisodeEnd(NamedTuple):
    """Episode totals tagged with the final collection chunk's actor version."""

    env_step: int
    actor_version: int
    episode_return: float
    length: int
    terminated: bool
    truncated: bool


class Mailbox:
    """Immutable versioned actor snapshots, latest-only. No waiting for new weights."""

    def __init__(self, value: ActorSnapshot) -> None:
        self._value = value
        self._lock = Lock()

    def get(self) -> ActorSnapshot:
        with self._lock:
            return self._value

    def publish(self, value: ActorSnapshot) -> None:
        with self._lock:
            self._value = value


def cpu_snapshot[T](tree: T, cpu: jax.Device) -> T:
    """Run in publisher thread. Device-to-host readiness is not a learner wait."""
    return jax.tree.map(lambda x: jax.device_put(np.asarray(x), cpu), tree)


def _put(queue: Queue[ExperienceChunk], value: ExperienceChunk, stop: Event) -> bool:
    while not stop.is_set():
        try:
            queue.put(value, timeout=0.05)
            return True
        except Full:
            pass
    return False


def collect(
    envs: Sequence[gym.Env],
    initial_obs: np.ndarray,
    actions: ActionSpace,
    policy: DiscretePolicy,
    mailbox: Mailbox,
    queue: Queue[ExperienceChunk],
    stop: Event,
    *,
    steps: int,
    chunk: int,
    jax_seed: int,
    cpu: jax.Device,
    events: SimpleQueue[EpisodeEnd],
) -> int:
    """Single CPU owner of environment lanes. Queue entries own their arrays."""
    obs = initial_obs.copy()
    lanes = len(envs)
    collected = 0
    key = jax.device_put(jax.random.key(jax_seed), cpu)
    infer = jax.jit(policy.sample_batch)
    returns = np.zeros(lanes, np.float64)
    lengths = np.zeros(lanes, np.int64)
    stalled = np.zeros(lanes, bool)
    with jax.default_device(cpu):
        while collected < steps and not stop.is_set():
            snapshot = mailbox.get()
            rows = []
            for _ in range(chunk):
                if steps <= collected or stop.is_set():
                    break
                key, sub = jax.random.split(key)
                a = np.array(infer(snapshot.actor, jax.device_put(obs, cpu), sub))
                next_obs, rewards, terminal, truncation, valid = [], [], [], [], []
                for i, env in enumerate(envs):
                    if stalled[i]:
                        sn = np.array(env.reset()[0], dtype=np.float32, copy=True)
                        r, term, trunc = 0.0, False, False
                        valid.append(False)
                        stalled[i] = False
                    else:
                        sn, r, term, trunc, _ = env.step(actions.native(a[i]))
                        sn = np.array(sn, dtype=np.float32, copy=True)
                        valid.append(True)
                        collected += 1
                        returns[i] += r
                        lengths[i] += 1
                        if term or trunc:
                            events.put(EpisodeEnd(
                                env_step=collected,
                                actor_version=snapshot.version,
                                episode_return=float(returns[i]),
                                length=int(lengths[i]),
                                terminated=bool(term),
                                truncated=bool(trunc),
                            ))
                            returns[i], lengths[i] = 0.0, 0
                            if term:
                                # No bootstrap: the terminal observation is unnecessary.
                                sn = np.array(env.reset()[0], dtype=np.float32, copy=True)
                            else:
                                # Keep the actual successor for bootstrapping. The next
                                # tick emits an invalid edge to the reset observation.
                                stalled[i] = True
                    next_obs.append(sn)
                    rewards.append(r)
                    terminal.append(term)
                    truncation.append(trunc)
                obs = np.stack(next_obs)
                rows.append(replay.Step(
                    a, np.asarray(rewards, np.float32), obs,
                    np.asarray(terminal, bool), np.asarray(truncation, bool),
                    np.asarray(valid, bool),
                ))
            if rows:
                batch = replay.Step(*(np.stack(xs) for xs in zip(*rows)))
                if not _put(queue, ExperienceChunk(snapshot.version, batch), stop):
                    break
    return collected


def evaluate(
    env_id: str,
    policy: DiscretePolicy,
    actions: ActionSpace,
    actor: Parameters,
    cpu: jax.Device,
    episodes: int,
    seed: int,
) -> dict[str, int | float | list[float]]:
    """Independent CPU evaluation of an immutable published actor."""
    env = gym.make(env_id)
    try:
        with jax.default_device(cpu):
            sample = jax.jit(lambda s, k: policy.sample_batch(actor, s, k))
            greedy = jax.jit(lambda s: jax.vmap(policy.greedy, in_axes=(None, 0))(actor, s))
            jax_seed, *episode_seeds = spawn_seeds(seed, episodes + 1)
            key = jax.device_put(jax.random.key(jax_seed), cpu)
            result: dict[str, int | float | list[float]] = {}
            for mode in ("sample", "actor"):
                scores = []
                terminated = truncated = 0
                for episode in range(episodes):
                    s, _ = env.reset(seed=episode_seeds[episode])
                    total = 0.0
                    while True:
                        x = jax.device_put(np.asarray(s, np.float32)[None], cpu)
                        key, sub = jax.random.split(key)
                        a = sample(x, sub) if mode == "sample" else greedy(x)
                        s, r, term, trunc, _ = env.step(
                            actions.native(np.asarray(a)[0])
                        )
                        total += float(r)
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

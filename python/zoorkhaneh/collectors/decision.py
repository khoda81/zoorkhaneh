"""One latent-conditioned decision for the observation on screen."""

from dataclasses import dataclass
from time import perf_counter

import jax
import numpy as np

from ..config import LatentMode


@dataclass(frozen=True)
class Choice:
    agent: int
    override: int | None

    @property
    def action(self) -> int:
        return self.agent if self.override is None else self.override


@dataclass(frozen=True)
class LastMove:
    choice: Choice
    z: tuple[float, ...]
    q: float
    gap: float
    reward: float
    continuation: float
    terminated: bool
    truncated: bool

    def residual(self, gamma: float) -> float:
        return self.reward + gamma * self.continuation - self.q


class Actor:
    """Only stepping or selecting a sampling mode advances the random stream."""

    def __init__(self, snapshot, device, seed, obs, mode: LatentMode):
        policy = snapshot.model.build()
        self._evaluate = jax.jit(policy.action_values)
        self._batch = jax.jit(jax.vmap(policy.action_values, in_axes=(None, 0, None)))
        self._sample = jax.jit(lambda key: policy.sample_latents(key, (), np.float32))
        self._obs = obs
        with jax.default_device(device):
            self._key = jax.random.key(seed)
        self._z = np.zeros(policy.latent_dim, dtype=np.float32)
        self.device = device
        self.load(snapshot)
        self.select(mode)

    def load(self, snapshot):
        self._params = jax.device_put(snapshot.snapshot.actor, self.device)
        self.snapshot = snapshot
        self._prediction = None

    def move(self, device):
        self.device = device
        self._key = jax.device_put(self._key, device)
        self.load(self.snapshot)

    @property
    def observation(self):
        return self._obs

    def review(self, observations):
        """Evaluate a saved path under one current snapshot and latent."""
        batch = jax.tree.map(lambda *leaves: np.stack(leaves), *observations)
        batch, z = jax.device_put((batch, self._z), self.device)
        values = np.asarray(self._batch(self._params, batch, z))
        if not np.isfinite(values).all():
            raise ValueError("non-finite action values in trajectory")
        return values

    @property
    def mode(self):
        return self._mode

    @property
    def z(self):
        return tuple(map(float, self._z))

    def select(self, mode: LatentMode):
        self._mode = mode
        if mode != LatentMode.CONSTANT:
            self._key, key = jax.random.split(self._key)
            self._z = np.array(self._sample(key))
            self._prediction = None

    def pin(self, coordinate, value):
        self.select(LatentMode.CONSTANT)
        self._z[coordinate] = value
        self._prediction = None

    @property
    def prediction(self):
        # The successor's bootstrap is also the next decision for fixed z.
        # Idle frames and repeated pointer events need no extra inference.
        if self._prediction is None:
            start = perf_counter()
            obs, z = jax.device_put((self._obs, self._z), self.device)
            values = np.asarray(self._evaluate(self._params, obs, z))
            latency_ms = (perf_counter() - start) * 1000
            if not np.isfinite(values).all():
                raise ValueError("policy returned non-finite action values")
            self._prediction = values, latency_ms
        return self._prediction

    def choose(self, override: int | None) -> Choice:
        # Even with an override, evaluate before Gym can reuse the observation.
        values, _ = self.prediction
        return Choice(int(values.argmax()), override)

    def finish(self, choice: Choice, reward, successor, terminated, truncated):
        """Close the old decision before resampling, refreshing, or resetting."""
        z = self.z
        values, _ = self.prediction
        q = float(values[choice.action])
        gap = float(values[choice.agent]) - q
        continuation = self._advance(
            successor, terminated or truncated, bootstrap=not terminated
        )
        return LastMove(choice, z, q, gap, reward, continuation, terminated, truncated)

    def skip(self, successor, done):
        self._advance(successor, done, bootstrap=False)

    def _advance(self, successor, done, *, bootstrap):
        self._obs = successor
        self._prediction = None
        continuation = float(self.prediction[0].max()) if bootstrap else 0.0
        if self.mode == LatentMode.STEP and not done:
            self.select(LatentMode.STEP)
        return continuation

    def reset(self, obs):
        self._obs = obs
        self._prediction = None
        if self.mode != LatentMode.CONSTANT:
            self.select(self.mode)

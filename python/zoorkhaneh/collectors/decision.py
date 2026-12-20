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
class Estimate:
    agent: int
    q: float
    gap: float
    bootstrap: float


class Actor:
    """Only stepping or selecting a sampling mode advances the random stream."""

    def __init__(self, snapshot, device, seed, obs, mode: LatentMode):
        policy = snapshot.snapshot.actor
        self._evaluate = jax.jit(type(policy).action_values)
        self._batch = jax.jit(jax.vmap(type(policy).action_values, in_axes=(None, 0, None)))
        self._sample = jax.jit(lambda actor, key: actor.sample_latents(key, (), np.float32))
        self._obs = obs
        with jax.default_device(device):
            self._key = jax.random.key(seed)
        self._z = np.zeros(policy.latent_dim, dtype=np.float32)
        self.device = device
        self.load(snapshot)
        self.select(mode)

    def load(self, snapshot):
        self._policy = jax.device_put(snapshot.snapshot.actor, self.device)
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
        values = np.asarray(self._batch(self._policy, batch, z))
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
            self._z = np.array(self._sample(self._policy, key))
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
            values = np.asarray(self._evaluate(self._policy, obs, z))
            latency_ms = (perf_counter() - start) * 1000
            if not np.isfinite(values).all():
                raise ValueError("policy returned non-finite action values")
            self._prediction = values, latency_ms
        return self._prediction

    def choose(self, override: int | None) -> Choice:
        # Even with an override, evaluate before Gym can reuse the observation.
        values, _ = self.prediction
        return Choice(int(values.argmax()), override)

    def finish(
        self, choice: Choice | None, successor, terminated, truncated
    ) -> Estimate | None:
        """Bootstrap with the same weights and latent used to choose the action."""
        if choice is not None:
            values = self.prediction[0]
        self._obs = successor
        self._prediction = None
        estimate = None
        if choice is not None:
            q = float(values[choice.action])
            gap = float(values[choice.agent]) - q
            bootstrap = 0.0 if terminated else float(self.prediction[0].max())
            estimate = Estimate(choice.agent, q, gap, bootstrap)
        if self.mode == LatentMode.STEP and not (terminated or truncated):
            self.select(LatentMode.STEP)
        return estimate

    def reset(self, obs):
        self._obs = obs
        self._prediction = None
        if self.mode != LatentMode.CONSTANT:
            self.select(self.mode)

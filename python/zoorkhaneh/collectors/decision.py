"""One sampled decision per step, shared by preview and play."""

from dataclasses import dataclass
from time import perf_counter

import jax
import numpy as np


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


@jax.jit
def _predict(policy, obs, latent):
    scores, successor = policy.action_values(obs, latent)
    return policy.values(obs), scores.argmax(), successor


class Actor:
    """Cache one sample until the observation or actor changes."""

    def __init__(self, snapshot, device, obs, *, seed=0):
        policy = snapshot.snapshot.actor
        self._evaluate = _predict
        self._batch = jax.jit(jax.vmap(type(policy).values, in_axes=(None, 0)))
        self._obs = obs
        self.device = device
        self.load(snapshot)
        self._latent = self._policy.initial_latent(
            jax.device_put(jax.random.key(seed), device)
        )

    def load(self, snapshot):
        self._policy = jax.device_put(snapshot.snapshot.actor, self.device)
        self.snapshot = snapshot
        self._prediction = None

    def move(self, device):
        self.device = device
        self._latent = jax.device_put(self._latent, device)
        self.load(self.snapshot)

    @property
    def observation(self):
        return self._obs

    def review(self, observations):
        """Evaluate a saved path under one current snapshot."""
        batch = jax.tree.map(lambda *leaves: np.stack(leaves), *observations)
        batch = jax.device_put(batch, self.device)
        values = np.asarray(self._batch(self._policy, batch))
        if not np.isfinite(values).all():
            raise ValueError("non-finite action values in trajectory")
        return values

    @property
    def prediction(self):
        # The successor's bootstrap is also the next decision for a fixed actor.
        # Idle frames and repeated pointer events need no extra inference.
        if self._prediction is None:
            start = perf_counter()
            obs = jax.device_put(self._obs, self.device)
            values, action, self._successor = self._evaluate(
                self._policy, obs, self._latent
            )
            values, action = jax.device_get((values, action))
            self._agent = int(action)
            latency_ms = (perf_counter() - start) * 1000
            if not np.isfinite(values).all():
                raise ValueError("policy returned non-finite action values")
            self._prediction = values, latency_ms
        return self._prediction

    def choose(self, override: int | None) -> Choice:
        # Even with an override, evaluate before Gym can reuse the observation.
        _ = self.prediction
        return Choice(self._agent, override)

    def finish(
        self, choice: Choice | None, successor, terminated, truncated
    ) -> Estimate | None:
        """Bootstrap with the same actor used to choose the action."""
        if choice is not None:
            values = self.prediction[0]
            self._latent = self._successor
        self._obs = successor
        self._prediction = None
        estimate = None
        if choice is not None:
            q = float(values[choice.action])
            gap = float(values.max()) - q
            bootstrap = 0.0 if terminated else float(self.prediction[0].max())
            estimate = Estimate(choice.agent, q, gap, bootstrap)
        return estimate

    def reset(self, obs):
        self._obs = obs
        self._prediction = None

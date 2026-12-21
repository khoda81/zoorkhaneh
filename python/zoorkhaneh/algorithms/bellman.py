"""State attention with scalar Bellman corrections on disjoint replay chains."""

from dataclasses import dataclass, field, replace
from typing import NamedTuple, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from ..engine import replay
from ..experience import LINK_BIT, LINKED, TemporalBatch
from .discrete import Encoder, residual_loss


class Solution(NamedTuple):
    values: jax.Array  # [node, action]
    pooled: jax.Array  # [feature, action]


class BellmanTable(NamedTuple):
    keys: jax.Array  # [node, feature]
    base: jax.Array  # [node, action]

    @property
    def input_dim(self) -> int:
        return self.keys.shape[1]

    @property
    def num_actions(self) -> int:
        return self.base.shape[1]

    def solve(
        self,
        queries: jax.Array,
        actions: jax.Array,
        rewards: jax.Array,
        edges: jax.Array,
        *,
        p: float,
    ) -> Solution:
        """Evaluate recorded actions exactly and shift each row's other actions together."""
        assert queries.shape == self.keys.shape
        n = len(self.keys)
        rows = jnp.arange(n)
        dtype = self.base.dtype
        recorded = (edges & LINK_BIT) != 0
        live = edges == LINKED
        actions = jnp.where(recorded, actions, 0)
        rewards = jnp.where(recorded, rewards, 0)
        alpha = jax.nn.softmax(queries, axis=1)
        beta = jax.nn.softmax(self.keys, axis=0, where=recorded[:, None])
        raw = self.base[rows, actions]
        # The scalar correction preserves the ordering of all free actions.
        taken = recorded[:, None] & (jnp.arange(self.num_actions) == actions[:, None])
        free = jnp.where(taken, -jnp.inf, self.base).max(axis=1)

        # Keep both the gain and its small complement accurate for long horizons.
        distance = np.arange(1, n + 1)
        log_gain = distance * (np.log1p(-p) if p != 1 else -np.inf)
        gains = jnp.asarray(np.exp(log_gain), dtype)
        losses = jnp.asarray(-np.expm1(log_gain), dtype)

        def evaluate(use_free):
            # Jump along consecutive recorded choices, including across ring wrap.
            # An exit points to itself and contributes no more prefix reward.
            follow = live & ~jnp.roll(use_free, -1)
            link = jnp.where(follow, (rows + 1) % n, rows)
            prefix = jnp.where(follow, rewards, 0)

            def double(i, carry):
                end, total = carry
                return end[end], total + gains[(1 << i) - 1] * total[end]

            end, prefix = lax.fori_loop(0, (n - 1).bit_length(), double, (link, prefix))
            steps = (end - rows) % n
            successor = (end + 1) % n
            gain = jnp.where(live[end], gains[steps], 0)
            prefix_gain = jnp.where(steps == 0, 1, gains[steps - 1])
            c = prefix + prefix_gain * rewards[end]
            c += gain * jnp.where(live[end], free[successor], 0)
            h = gain[:, None] * alpha[successor]

            # (I - beta.T H) u = beta.T (c - raw). Use the all-ones vector
            # as the final basis vector. Its column is the exit mass, which
            # would lose tiny p to cancellation in 1 - sum(beta.T H).
            matrix = jnp.eye(self.input_dim, dtype=dtype) - beta.T @ h
            mass = beta.T @ jnp.where(live[end], losses[steps], 1)
            matrix = matrix.at[:, -1].set(jnp.where(recorded.any(), mass, 1))
            coeff = jnp.linalg.solve(matrix, beta.T @ (c - raw))
            u = coeff.at[-1].set(0) + coeff[-1]
            return c + h @ u, alpha @ u

        def improve(state):
            _, use_free, count = state
            y, correction = evaluate(use_free)
            alternative = free + correction
            scale = jnp.maximum(1, jnp.maximum(jnp.abs(y), jnp.abs(alternative)))
            tolerance = 8 * jnp.finfo(dtype).eps * scale
            advantage = jnp.where(use_free, y - alternative, alternative - y)
            return use_free, use_free ^ (recorded & (tolerance < advantage)), count + 1

        initial = ~recorded | (raw < free)
        previous, policy, _ = lax.while_loop(
            lambda state: (state[2] < 64) & jnp.any(state[0] != state[1]),
            improve,
            (~initial, initial, 0),
        )
        # Only the evaluation at the final discrete choices participates in AD.
        y, correction = evaluate(policy)
        values = jnp.where(taken, y[:, None], self.base + correction[:, None])
        values = jnp.where(jnp.all(previous == policy), values, jnp.nan)
        return Solution(values, beta.T @ values)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BellmanPolicy[Obs]:
    encoder: Encoder[Obs]
    decoder: BellmanTable
    replay: replay.FlatReplay
    p: float = field(metadata={"static": True})

    @classmethod
    def create(
        cls,
        encoder: Encoder[Obs],
        observation_spec,
        num_actions: int,
        *,
        capacity: int,
        p: float,
        latent_dim: int = 0,
    ) -> Self:
        assert 0 <= p <= 1, f"{p=}"
        assert 0 <= latent_dim, f"{latent_dim=}"
        width = encoder.embed_dim + latent_dim
        assert 0 < width, f"{width=}"
        assert 0 < num_actions, f"{num_actions=}"
        assert 2 <= capacity, f"{capacity=}"
        decoder = BellmanTable(
            jnp.zeros((capacity, width), jnp.float32),
            jnp.zeros((capacity, num_actions), jnp.float32),
        )
        memory = replay.flat_init(capacity, observation_spec, action_dtype=jnp.int32)
        return cls(encoder, decoder, memory, float(p))

    @property
    def latent_dim(self) -> int:
        return self.decoder.input_dim - self.encoder.embed_dim

    @property
    def num_actions(self) -> int:
        return self.decoder.num_actions

    def partition(self):
        """Pass only the encoder and decoder to grad and Optax."""

        def bind(weights):
            encoder, decoder = weights
            return replace(self, encoder=encoder, decoder=decoder)

        return (self.encoder, self.decoder), bind

    @jax.jit
    def insert(self, writes: replay.Patch | None, key: jax.Array, optimizer_state=()):
        """Apply one multi-head patch and return the new policy and optimizer state.

        Pass the learner's optimizer state after initialization. Only replaced
        nodes get fresh parameters and moments. Edge-only changes keep theirs.
        """
        if writes is None:
            return self, optimizer_state

        def initialize(x, rng):
            rows = random.normal(rng, (len(writes.nodes), x.shape[1]), dtype=x.dtype)
            return x.at[writes.nodes].set(rows, mode="drop")

        keys, base = random.split(key)
        decoder = BellmanTable(
            initialize(self.decoder.keys, keys), initialize(self.decoder.base, base)
        )

        def reset(leaf):
            if isinstance(leaf, BellmanTable):
                return jax.tree.map(
                    lambda x: x.at[writes.nodes].set(0, mode="drop"), leaf
                )
            return leaf

        # Adam moments mirror the trainable tree. Leave the global step intact.
        optimizer_state = jax.tree.map(
            reset, optimizer_state, is_leaf=lambda x: isinstance(x, BellmanTable)
        )
        memory = replay.patch(self.replay, writes)
        return replace(self, decoder=decoder, replay=memory), optimizer_state

    def solve(self, latent: jax.Array) -> Solution:
        assert latent.shape == (self.latent_dim,), (
            f"{latent.shape=}, {self.latent_dim=}"
        )
        embeddings = jax.vmap(self.encoder.encode)(self.replay.storage.obs)
        # A batched zero-width latent would replicate the same solve per window.
        if self.latent_dim:
            z = jnp.broadcast_to(latent, (len(embeddings), self.latent_dim))
            embeddings = jnp.concatenate((embeddings, z), axis=1)
        return self.decoder.solve(
            embeddings,
            self.replay.storage.act,
            self.replay.storage.reward,
            self.replay.edge,
            p=self.p,
        )

    def _read(self, solution: Solution, obs: Obs, latent: jax.Array) -> jax.Array:
        def equal(rows, value):
            return jnp.all((rows == value).reshape(len(rows), -1), axis=1)

        # A live endpoint has no outgoing action but participates in bootstraps.
        edge = self.replay.edge
        matches = ((edge & LINK_BIT) != 0) | jnp.roll(edge == LINKED, 1)
        for match in jax.tree.leaves(jax.tree.map(equal, self.replay.storage.obs, obs)):
            matches &= match
        query = jnp.concatenate((self.encoder.encode(obs), latent))
        return jnp.where(
            matches.any(),
            solution.values[matches.argmax()],
            jax.nn.softmax(query) @ solution.pooled,
        )

    def action_values(self, obs: Obs, latent: jax.Array) -> jax.Array:
        return self._read(self.solve(latent), obs, latent)

    def act(self, obs: Obs, latent: jax.Array) -> jax.Array:
        return self.action_values(obs, latent).argmax(-1).astype(jnp.int32)

    def sample_latents(
        self, rng_key: jax.Array, batch_shape: tuple[int, ...], dtype
    ) -> jax.Array:
        return random.normal(rng_key, (*batch_shape, self.latent_dim), dtype=dtype)

    def sample(self, obs: Obs, rng_key: jax.Array) -> jax.Array:
        return self.act(obs, self.sample_latents(rng_key, (), jnp.float32))

    def sample_batch(self, obs: Obs, rng_key: jax.Array) -> jax.Array:
        n = len(jax.tree.leaves(obs)[0])
        latents = self.sample_latents(rng_key, (n,), jnp.float32)
        return jax.vmap(self.act)(obs, latents)

    def loss(self, batch: TemporalBatch[Obs], rng_key: jax.Array) -> jax.Array:
        latents = self.sample_latents(rng_key, (len(batch.edge),), jnp.float32)

        def window(obs, latent):
            solution = self.solve(latent)
            return jax.vmap(lambda x: self._read(solution, x, latent))(obs)

        return residual_loss(jax.vmap(window)(batch.obs, latents), batch, self.p)

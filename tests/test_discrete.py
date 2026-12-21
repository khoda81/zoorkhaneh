import jax
import jax.numpy as jnp
import numpy as np
import pytest
from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.engine import replay
from zoorkhaneh.models.layers import CNNEncoder, DenseDecoder, IdentityEncoder, Linear


@pytest.mark.parametrize("cnn,obs_dim", [(False, 4), (True, 1024)])
@pytest.mark.parametrize("latent_dim", [1, 3])
def test_full_residual_and_batching(cnn, obs_dim, latent_dim):
    enc_key, dec_key = jax.random.split(jax.random.key(0))
    encoder = (
        CNNEncoder.create(enc_key, (obs_dim,), (16, 32, 64))
        if cnn
        else IdentityEncoder(obs_dim)
    )
    decoder = DenseDecoder.create(dec_key, encoder.embed_dim + latent_dim, (8, 8), 3)
    policy = DiscretePolicy(encoder, decoder, 0.01)
    assert policy.latent_dim == latent_dim
    assert policy.num_actions == 3
    obs = jax.random.normal(jax.random.key(1), (2, obs_dim))
    batch = replay.TemporalBatch(
        jnp.stack((obs, -obs), axis=1),
        jnp.array([[0], [2]]),
        jnp.array([[1.0], [-1.0]]),
        jnp.array([[replay.LINKED], [replay.TERMINAL]], jnp.uint8),
    )
    key = jax.random.key(2)
    latents = jax.random.normal(key, (2, latent_dim))

    def reference(p):
        values = jax.vmap(p.values_at)(obs, latents)
        next_values = jax.vmap(p.values_at)(-obs, latents)
        return jnp.mean(
            (
                batch.reward[:, 0]
                + 0.99 * jnp.where(batch.bootstrap[:, 0], next_values.max(-1), 0.0)
                - values[jnp.arange(2), batch.act[:, 0]]
            )
            ** 2
        )

    actual, grads = jax.jit(jax.value_and_grad(lambda p: p.loss(batch, key)))(policy)
    assert grads.p == policy.p
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(grads))
    expected, ref_grads = jax.value_and_grad(reference)(policy)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(grads), jax.tree.leaves(ref_grads)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)
    actions = jax.jit(DiscretePolicy.sample_batch)(policy, obs, key)
    np.testing.assert_array_equal(actions, jax.vmap(policy.act)(obs, latents))
    latent = policy.initial_latent(key)
    step = jax.jit(DiscretePolicy.action_values)
    values, successor = step(policy, obs[0], latent)
    np.testing.assert_allclose(values, policy.values_at(obs[0], latent.z), atol=1e-6)
    assert not np.array_equal(latent.z, successor.z)
    repeated, again = step(policy, obs[0], latent)
    np.testing.assert_array_equal(values, repeated)
    np.testing.assert_array_equal(successor.z, again.z)


def test_policy_dimensions_and_query():
    decoder = DenseDecoder.create(jax.random.key(42), 3, (), 2)
    with pytest.raises(AssertionError, match="embed_dim"):
        DiscretePolicy(IdentityEncoder(-1), decoder, 0.01)
    with pytest.raises(AssertionError, match="latent_dim"):
        DiscretePolicy(IdentityEncoder(4), decoder, 0.01)
    empty = Linear(jnp.empty((3, 0)), jnp.empty(0))
    with pytest.raises(AssertionError, match="num_actions"):
        DiscretePolicy(IdentityEncoder(3), DenseDecoder((), empty), 0.01)

    query = jnp.arange(3, dtype=jnp.float32)
    for width in range(4):
        policy = DiscretePolicy(IdentityEncoder(width), decoder, 0.01)
        np.testing.assert_array_equal(
            policy.values_at(query[:width], query[width:]),
            decoder.decode(query, p=0.01),
        )
        with pytest.raises(AssertionError, match="latent.shape"):
            policy.values_at(query[:width], jnp.ones(4))


def test_temporal_gradient_matches_individual_masked_residuals():
    policy = DiscretePolicy(
        IdentityEncoder(4), DenseDecoder.create(jax.random.key(0), 5, (8, 8), 3), 0.01
    )
    key = jax.random.key(1)
    obs = jax.random.normal(jax.random.key(2), (2, 5, 4))
    batch = replay.TemporalBatch(
        obs,
        jnp.array([[0, 1, -999, 2], [2, 0, 1, -999]]),
        jnp.array([[2.0, 2.0, -4.0, 3.0], [-1.0, 4.0, 2.0, -5.0]]),
        jnp.array([[3, 2, 0, 3], [3, 3, 2, 0]], jnp.uint8),
    )
    latents = policy.sample_latents(key, (2,), obs.dtype)

    def reference(p):
        terms = []
        for b, t in [(0, 0), (0, 1), (0, 3), (1, 0), (1, 1), (1, 2)]:
            q = p.values_at(obs[b, t], latents[b])
            successor = p.values_at(obs[b, t + 1], latents[b])
            target = batch.reward[b, t] + 0.99 * batch.bootstrap[b, t] * successor.max()
            terms.append((target - q[batch.act[b, t]]) ** 2)
        return sum(terms) / len(terms)

    loss, grad = jax.jit(jax.value_and_grad(lambda p: p.loss(batch, key)))(policy)
    want, want_grad = jax.value_and_grad(reference)(policy)
    np.testing.assert_allclose(loss, want, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(grad), jax.tree.leaves(want_grad)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)

    empty = batch._replace(edge=jnp.zeros_like(batch.edge))
    loss, grad = jax.value_and_grad(lambda p: p.loss(empty, key))(policy)
    assert loss == 0
    assert all(np.all(np.asarray(x) == 0) for x in jax.tree.leaves(grad))


@pytest.mark.parametrize(
    "p, q, v, expected",
    [
        (1e-4, 9999, 9999, 1e-4),
        (1e-8, 5e7, 5e7, 0.5),
        (0.0, 1e8, 1e8, 1.0),
        (1.0, 0, 1e8, 1.0),
    ],
)
def test_float32_loss_retains_small_reward_corrections(p, q, v, expected):
    output = Linear(jnp.ones((1, 1), jnp.float32), jnp.zeros(1, jnp.float32))
    policy = DiscretePolicy(IdentityEncoder(1), DenseDecoder((), output), p)
    batch = replay.TemporalBatch(
        jnp.array([[[q], [v]]], jnp.float32),
        jnp.zeros((1, 1), jnp.int32),
        jnp.ones((1, 1), jnp.float32),
        jnp.array([[replay.LINKED]], jnp.uint8),
    )
    loss, grad = jax.jit(jax.value_and_grad(DiscretePolicy.loss))(
        policy, batch, jax.random.key(42)
    )
    np.testing.assert_allclose(loss, expected**2, rtol=1e-3, atol=0)
    if p == 1e-4:
        np.testing.assert_allclose(
            grad.decoder.output.bias, -2 * p * expected, rtol=2e-3, atol=0
        )

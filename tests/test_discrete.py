import jax
import jax.numpy as jnp
import numpy as np
import pytest
from zoorkhaneh.algorithms.discrete import DiscretePolicy, Parameters
from zoorkhaneh.engine import replay
from zoorkhaneh.models.layers import CNNEncoder, DenseDecoder, IdentityEncoder


@pytest.mark.parametrize("cnn,obs_dim", [(False, 4), (True, 1024)])
@pytest.mark.parametrize("latent_dim", [1, 3])
def test_full_residual_and_batching(cnn, obs_dim, latent_dim):
    encoder = CNNEncoder((obs_dim,), (16, 32, 64)) if cnn else IdentityEncoder((obs_dim,))
    policy = DiscretePolicy.create(
        3, encoder, lambda d, n: DenseDecoder((8, 8), d, n), p=.01, latent_dim=latent_dim
    )
    params = policy.init(jax.random.key(0))
    obs = jax.random.normal(jax.random.key(1), (2, obs_dim))
    batch = replay.TemporalBatch(
        jnp.stack((obs, -obs), axis=1), jnp.array([[0], [2]]),
        jnp.array([[1.], [-1.]]),
        jnp.array([[replay.LINKED], [replay.TERMINAL]], jnp.uint8),
    )
    key = jax.random.key(2)
    latents = jax.random.normal(key, (2, latent_dim))

    def reference(p):
        values = jax.vmap(policy.action_values, in_axes=(None, 0, 0))(p, obs, latents)
        next_values = jax.vmap(policy.action_values, in_axes=(None, 0, 0))(p, -obs, latents)
        return jnp.mean((batch.reward[:, 0] + .99 * jnp.where(batch.bootstrap[:, 0], next_values.max(-1), 0.)
                         - values[jnp.arange(2), batch.act[:, 0]])**2)

    actual, grads = jax.jit(jax.value_and_grad(lambda p: policy.loss(p, batch, key)))(params)
    expected, ref_grads = jax.value_and_grad(reference)(params)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(grads), jax.tree.leaves(ref_grads)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)
    actions = jax.jit(policy.sample_batch)(params, obs, key)
    np.testing.assert_array_equal(actions, jax.vmap(policy.act, in_axes=(None, 0, 0))(params, obs, latents))
    z = policy.sample_latents(key, (), jnp.float32)
    np.testing.assert_array_equal(policy.sample(params, obs[0], key),
                                  policy.action_values(params, obs[0], z).argmax())


@pytest.mark.parametrize("num_actions,obs_shape,latent_dim", [(0, (4,), 1), (2, (0,), 1), (2, (4,), -1)])
def test_invalid_policy_dimensions(num_actions, obs_shape, latent_dim):
    with pytest.raises(ValueError):
        DiscretePolicy.create(
            num_actions, IdentityEncoder(obs_shape),
            lambda d, n: DenseDecoder((8, 8), d, n), p=.01, latent_dim=latent_dim,
        )


def test_decoder_cannot_silently_change_latent_width():
    with pytest.raises(ValueError, match="input dimension"):
        DiscretePolicy.create(
            2, IdentityEncoder((4,)), lambda d, n: DenseDecoder((), d + 1, n),
            p=0.0, latent_dim=0,
        )


def test_temporal_gradient_matches_individual_masked_residuals():
    policy = DiscretePolicy.create(
        3, IdentityEncoder((4,)), lambda d, n: DenseDecoder((8, 8), d, n), p=.01, latent_dim=1
    )
    params = policy.init(jax.random.key(0))
    key = jax.random.key(1)
    obs = jax.random.normal(jax.random.key(2), (2, 5, 4))
    batch = replay.TemporalBatch(
        obs, jnp.array([[0, 1, -999, 2], [2, 0, 1, -999]]),
        jnp.array([[2., 2., -4., 3.], [-1., 4., 2., -5.]]),
        jnp.array([[3, 2, 0, 3], [3, 3, 2, 0]], jnp.uint8),
    )
    latents = policy.sample_latents(key, (2,), obs.dtype)

    def reference(p):
        terms = []
        for b, t in [(0, 0), (0, 1), (0, 3), (1, 0), (1, 1), (1, 2)]:
            q = policy.action_values(p, obs[b, t], latents[b])
            successor = policy.action_values(p, obs[b, t + 1], latents[b])
            target = batch.reward[b, t] + .99 * batch.bootstrap[b, t] * successor.max()
            terms.append((target - q[batch.act[b, t]]) ** 2)
        return sum(terms) / len(terms)

    loss, grad = jax.jit(jax.value_and_grad(lambda p: policy.loss(p, batch, key)))(params)
    want, want_grad = jax.value_and_grad(reference)(params)
    np.testing.assert_allclose(loss, want, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(grad), jax.tree.leaves(want_grad)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)

    empty = batch._replace(edge=jnp.zeros_like(batch.edge))
    loss, grad = jax.value_and_grad(lambda p: policy.loss(p, empty, key))(params)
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
    policy = DiscretePolicy.create(
        1, IdentityEncoder((1,)), lambda d, n: DenseDecoder((), d, n), p=p
    )
    params = Parameters(
        (), ((jnp.ones((1, 1), jnp.float32), jnp.zeros(1, jnp.float32)),)
    )
    batch = replay.TemporalBatch(
        jnp.array([[[q], [v]]], jnp.float32),
        jnp.zeros((1, 1), jnp.int32),
        jnp.ones((1, 1), jnp.float32),
        jnp.array([[replay.LINKED]], jnp.uint8),
    )
    loss, grad = jax.jit(jax.value_and_grad(policy.loss))(
        params, batch, jax.random.key(42)
    )
    np.testing.assert_allclose(loss, expected**2, rtol=1e-3, atol=0)
    if p == 1e-4:
        np.testing.assert_allclose(
            grad.decoder[0][1], -2 * p * expected, rtol=2e-3, atol=0
        )

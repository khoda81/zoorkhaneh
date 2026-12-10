import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import replay
from zoorkhaneh.algorithms.discrete import DiscretePolicy
from zoorkhaneh.models.layers import CNNEncoder, DenseDecoder, IdentityEncoder


@pytest.mark.parametrize("cnn,obs_dim", [(False, 4), (True, 1024)])
@pytest.mark.parametrize("latent_dim", [1, 3])
def test_full_residual_and_batching(cnn, obs_dim, latent_dim):
    encoder = CNNEncoder((obs_dim,), (16, 32, 64)) if cnn else IdentityEncoder((obs_dim,))
    policy = DiscretePolicy.create(
        3, encoder, lambda e, d, n: DenseDecoder(e, d, n, (8, 8)), latent_dim
    )
    params = policy.init(jax.random.key(0))
    obs = jax.random.normal(jax.random.key(1), (2, obs_dim))
    batch = replay.Batch(obs, jnp.array([0, 2]), jnp.array([1., -1.]),
                         jnp.array([True, False]), -obs)
    key = jax.random.key(2)
    latents = jax.random.normal(key, (2, latent_dim))

    def reference(p):
        values = jax.vmap(policy.action_values, in_axes=(None, 0, 0))(p, obs, latents)
        next_values = jax.vmap(policy.action_values, in_axes=(None, 0, 0))(p, -obs, latents)
        return jnp.mean((batch.reward + .99 * jnp.where(batch.bootstrap, next_values.max(-1), 0.)
                         - values[jnp.arange(2), batch.act])**2)

    actual, grads = jax.jit(jax.value_and_grad(lambda p: policy.loss(p, batch, key, .99)))(params)
    expected, ref_grads = jax.value_and_grad(reference)(params)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(grads), jax.tree.leaves(ref_grads)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)
    actions = jax.jit(policy.sample_batch)(params, obs, key)
    np.testing.assert_array_equal(actions, jax.vmap(policy.act, in_axes=(None, 0, 0))(params, obs, latents))
    evaluation = policy.evaluation_action_values(params, obs[0])
    np.testing.assert_array_equal(policy.greedy(params, obs[0]), evaluation.mean(0).argmax())


@pytest.mark.parametrize("num_actions,obs_shape,latent_dim", [(0, (4,), 1), (2, (0,), 1), (2, (4,), 0)])
def test_invalid_policy_dimensions(num_actions, obs_shape, latent_dim):
    with pytest.raises(AssertionError):
        DiscretePolicy.create(
            num_actions, IdentityEncoder(obs_shape),
            lambda e, d, n: DenseDecoder(e, d, n, (8, 8)), latent_dim,
        )

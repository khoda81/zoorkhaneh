import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import networks, rmrl


@pytest.mark.parametrize("architecture", [a for a in networks.ARCHITECTURES if a != "cnn"])
def test_batched_continuous_regret_matches_individual_calls(architecture):
    model = rmrl.Model(3, 2, False, (8, 8), architecture=architecture, feature_dim=5)
    params = rmrl.init(model, jax.random.key(42))
    obs = jax.random.normal(jax.random.key(8), (4, 3))
    act = jax.random.uniform(jax.random.key(9), (4, 2), minval=-1, maxval=1)
    anchor = jnp.tanh(model.apply(params.anchor, obs))

    def batched(p):
        distances = rmrl.continuous_distances(model, p, obs, (act, anchor))
        return distances[0].sum(), distances

    (_, distances), grads = jax.jit(jax.value_and_grad(batched, has_aux=True))(params)
    np.testing.assert_allclose(
        distances[0], rmrl.distance(model, params, obs, act), atol=1e-6
    )
    np.testing.assert_allclose(distances[1], 0, atol=1e-7)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(grads))
    assert params.feature.affine[-1][1].shape == (5,)


def test_tanh_network_reuses_original_initializer_and_forward():
    key = jax.random.key(7)
    sizes = (3, 8, 8, 2)
    params = networks.init(key, sizes, "tanh", "native")
    x = jnp.ones((2, 3))
    expected = x
    for i, subkey in enumerate(jax.random.split(key, len(sizes) - 1)):
        n_in, n_out = sizes[i : i + 2]
        w = jax.random.uniform(
            subkey, (n_in, n_out), minval=-(n_in**-0.5), maxval=n_in**-0.5
        )
        np.testing.assert_array_equal(w, params.affine[i][0])
        expected = expected @ w
        if i < len(sizes) - 2:
            expected = jnp.tanh(expected)
    np.testing.assert_array_equal(expected, networks.forward(params, x, "tanh"))
    trace = networks.forward(params, x, "tanh", record=True)
    np.testing.assert_array_equal(trace.output, expected)
    assert len(trace.layers) == len(sizes) - 2
    for layer in trace.layers:
        np.testing.assert_array_equal(layer.activation, jnp.tanh(layer.preactivation))
        np.testing.assert_array_equal(layer.output, layer.activation)


def test_cnn_discrete_loss_and_batched_forward():
    model = rmrl.Model(32 * 32, 5, True, (32, 32), architecture="cnn", critic="direct")
    params = rmrl.init(model, jax.random.key(42))
    s = jax.random.uniform(jax.random.key(0), (4, 1024))
    sn = s * 0.9
    b = (s, jnp.arange(4), jnp.ones(4), jnp.ones(4, bool), sn)
    q, qn = model.apply(params.feature, jnp.stack((s, sn)))
    np.testing.assert_allclose(q, model.apply(params.feature, s), atol=1e-6)
    assert q.shape == qn.shape == (4, 5)
    assert rmrl.greedy(model, params.actor, s).shape == (4,)
    objective = lambda p: rmrl.loss(model, p, b, jax.random.key(3), 0.99, "exact")[0]
    value, grads = jax.jit(jax.value_and_grad(objective))(params)
    assert np.isfinite(value)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(grads))
    assert params.actor[0].affine[0][0].shape == (3, 3, 1, 16)

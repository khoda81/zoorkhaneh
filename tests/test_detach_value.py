"""The semi-gradient changes only the successor-value derivative."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import replay, rmrl


@pytest.mark.parametrize("discrete", [True, False])
@pytest.mark.parametrize("gamma,bootstrap", [(.99, True), (.99, False), (0., True)])
def test_detach_value(discrete, gamma, bootstrap):
    model = rmrl.Model(3, 2, discrete, (4, 4), 4)
    p = rmrl.init(model, jax.random.key(0))
    s = jnp.array([[.2, -.3, .8], [-.5, .7, .1]])
    a = jnp.array([0, 1]) if discrete else jnp.zeros((2, 2))
    b = replay.Batch(s, a, jnp.array([.7, -1.]),
                     jnp.full((2,), bootstrap), -s)
    k = jax.random.key(1)
    def objective(p, detach):
        return rmrl.loss(model, p, b, k, gamma, "single",
                         detach_value=detach)[0]

    full, gf = jax.value_and_grad(objective)(p, False)
    semi, gs = jax.value_and_grad(objective)(p, True)
    np.testing.assert_array_equal(full, semi)
    for x, y in zip(jax.tree.leaves((gf.actor, gf.feature, gf.anchor)),
                    jax.tree.leaves((gs.actor, gs.feature, gs.anchor))):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)

    v = model.apply(p.value, s)[..., 0]
    vn, pullback = jax.vjp(lambda net: model.apply(net, -s)[..., 0], p.value)
    e = b.reward + gamma * jnp.where(b.bootstrap, vn, 0.) - v
    e += rmrl.distance(model, p, s, a)
    correction, = pullback(2 * gamma * b.bootstrap * e / e.size)
    for x, y, c in zip(jax.tree.leaves(gf.value), jax.tree.leaves(gs.value),
                       jax.tree.leaves(correction)):
        np.testing.assert_allclose(x - y, c, rtol=1e-5, atol=2e-7)
    if gamma and bootstrap:
        assert any(np.any(np.abs(x) > 1e-5) for x in jax.tree.leaves(correction))

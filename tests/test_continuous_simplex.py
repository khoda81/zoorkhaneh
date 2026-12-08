"""Continuous conditional simplex: sampling and isolated gradient contracts."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import rmrl, simplex


def constant(net, bias):
    net = jax.tree.map(jnp.zeros_like, net)
    w, _ = net.affine[-1]
    return net._replace(affine=(*net.affine[:-1], (w, jnp.array(bias))))


@pytest.mark.parametrize("dim", [1, 3])
def test_counterfactual_rollouts(dim):
    m = rmrl.Model(2, dim, False, (4,), bins=4, policy="simplex")
    p = rmrl.init(m, jax.random.key(0))
    actor = tuple(constant(net, [0., 0., 0., 2.]) for net in p.actor)
    s = jnp.zeros((5, 2))
    b, lp = jax.jit(lambda k: rmrl.draw(m, actor, s, k))(jax.random.key(1))
    assert np.all(np.asarray(b) >= .5)
    np.testing.assert_allclose(lp, dim * np.log(2), atol=1e-6)
    branches = jax.jit(lambda k: rmrl.counterfactual_actions(
        m, actor, s, b, k))(jax.random.key(2))
    assert branches.shape == (dim, 4, 5, dim)
    for i in range(dim):
        # Every forced bin is represented even though the actor assigns zero mass to three.
        for j in range(4):
            assert np.all(np.asarray(branches[i, j, :, i]) >= -1 + j*.5)
            assert np.all(np.asarray(branches[i, j, :, i]) <= -1 + (j+1)*.5)
        np.testing.assert_allclose(branches[i, :, :, :i],
                                   np.broadcast_to(b[None, :, :i], (4, 5, i)))
        assert np.all(np.asarray(branches[i, :, :, i+1:]) >= .5)


def test_suffix_conditioned_on_intervention():
    # Second coordinate chooses low or high bin depending on first coordinate.
    m = rmrl.Model(1, 2, False, (), bins=2, policy="simplex")
    p = rmrl.init(m, jax.random.key(0))
    first = constant(p.actor[0], [0., 2.])
    second = p.actor[1]._replace(affine=((jnp.array([[0., 0.], [-10., 10.]]),
                                         jnp.zeros(2)),))
    s = jnp.zeros((32, 1))
    b, _ = rmrl.draw(m, (first, second), s, jax.random.key(1))
    branches = rmrl.counterfactual_actions(m, (first, second), s, b, jax.random.key(2))
    # For |a0| > .05 the projection makes suffix deterministic by sign.
    x = np.asarray(branches[0, :, :, 0])
    y = np.asarray(branches[0, :, :, 1])
    assert np.all(y[x < -.05] < 0)
    assert np.all(y[x > .05] >= 0)


@pytest.mark.parametrize("dim", [1, 3])
def test_continuous_loss_full_critic_gradient(dim):
    m = rmrl.Model(2, dim, False, (4,), bins=4, feature_dim=4, policy="simplex")
    p = rmrl.init(m, jax.random.key(0))
    s = jnp.array([[.2, -.3], [.8, .1]])
    batch = (s, jnp.zeros((2, dim)), jnp.array([1., -1.]), jnp.array([True, False]), -s)
    key = jax.random.key(1)
    draw_key, _ = jax.random.split(key)
    b, _ = rmrl.draw(m, p.actor, s, draw_key)

    def reference(params):
        da, db = rmrl.continuous_distances(m, params, s, (batch[1], b))
        v, vn = m.apply(params.value, jnp.stack((s, -s)))[..., 0]
        e = batch[2] + .99*jnp.where(batch[3], vn, 0.) - v + da
        return (e**2 + db**2).mean()

    value, grads = jax.jit(jax.value_and_grad(
        lambda p: rmrl.loss(m, p, batch, key, .99, "single")[0]))(p)
    ref, rg = jax.value_and_grad(reference)(p)
    np.testing.assert_allclose(value, ref, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(grads[1:]), jax.tree.leaves(rg[1:])):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    assert all(np.isfinite(a).all() for a in jax.tree.leaves(grads.actor))


def test_zero_mass_continuous_bin_can_recover():
    # D=(a-mu)^2 with anchor near -1; force actor entirely into high bin.
    m = rmrl.Model(1, 1, False, (), bins=2, feature_dim=1, policy="simplex")
    p = rmrl.init(m, jax.random.key(0))
    actor = (constant(p.actor[0], [-4., 4.]),)
    anchor = constant(p.anchor, [-5.])
    feature = p.feature._replace(affine=((jnp.array([[0.], [1.]]), jnp.zeros(1)),))
    p = p._replace(actor=actor, anchor=anchor, feature=feature)
    s = jnp.zeros((32, 1))
    b, _ = rmrl.draw(m, actor, s, jax.random.key(1))
    g = jax.grad(lambda p: rmrl.continuous_simplex_correction(
        m, p, s, b, jax.random.key(2)).mean())(p)
    bias = g.actor[0].affine[-1][1]
    assert bias[0] < 0 and bias[1] > 0
    np.testing.assert_allclose(bias.sum(), 0, atol=1e-6)
    for x in jax.tree.leaves(g[1:]):
        np.testing.assert_array_equal(x, jnp.zeros_like(x))

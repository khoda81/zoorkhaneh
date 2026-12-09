"""Single-sample objective: exact enumeration and continuous reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import replay, rmrl


@pytest.mark.parametrize("gamma", [0.0, 0.99, 1.0])
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("regret_gap", rmrl.REGRET_GAPS)
def test_single_expected_joint_gradient(monkeypatch, gamma, bootstrap, regret_gap):
    model = rmrl.Model(3, 4, True, (8, 8))
    p = rmrl.init(model, jax.random.key(0))
    s = jnp.array([[0.2, -0.3, 0.8]])
    b = replay.Batch(s, jnp.array([1]), jnp.array([0.7]), jnp.array([bootstrap]), -s)
    k = jax.random.key(1)
    # Freeze the outer sampling probabilities, differentiate each surrogate.
    probs = jax.nn.softmax(model.apply(p.actor[0], s))[0]
    expected = jax.value_and_grad(
        lambda x: rmrl.loss(
            model, x, b, k, gamma, "single-exact", regret_gap=regret_gap
        )[0]
    )(p)
    vals, grads = [], []
    for a in range(model.action_dim):

        def fixed_draw(model, actor, obs, _key, a=a):
            lp = jax.nn.log_softmax(model.apply(actor[0], obs))
            return rmrl.PolicyDraw(jnp.full(obs.shape[:-1], a, jnp.int32), lp[..., a])

        monkeypatch.setattr(rmrl, "draw", fixed_draw)
        v, g = jax.value_and_grad(
            lambda x: rmrl.loss(model, x, b, k, gamma, "single", regret_gap=regret_gap)[
                0
            ]
        )(p)
        vals.append(v)
        grads.append(g)
    actual = (
        jnp.dot(probs, jnp.stack(vals)),
        jax.tree.map(lambda *xs: sum(w * x for w, x in zip(probs, xs)), *grads),
    )
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(x, y, rtol=3e-4, atol=3e-6)


def test_linear_gap_trains_both_actor_and_direct_critic():
    model = rmrl.Model(1, 2, True, (), critic="direct")
    key = jax.random.key(0)
    p = rmrl.init(model, key)
    weights, _ = p.feature.affine[-1]
    p = p._replace(
        feature=p.feature._replace(affine=((weights, jnp.array([2.0, 0.0])),))
    )
    s = jnp.zeros((1, 1))
    batch = replay.Batch(s, jnp.array([0]), jnp.array([2.0]), jnp.array([False]), s)
    (loss, meters), grad = jax.value_and_grad(
        lambda p: rmrl.loss(
            model, p, batch, key, 0.99, "single-exact", regret_gap="linear"
        ),
        has_aux=True,
    )(p)
    np.testing.assert_allclose(loss, 1.0)
    np.testing.assert_allclose(meters["bellman_loss"], 0.0)
    np.testing.assert_allclose(grad.feature.affine[-1][1], [0.5, -0.5])
    np.testing.assert_allclose(grad.actor[0].affine[-1][1], [-0.5, 0.5])


@pytest.mark.parametrize("dim", [1, 3, 6])
@pytest.mark.parametrize("regret_gap", rmrl.REGRET_GAPS)
def test_continuous_single_reference(dim, regret_gap):
    model = rmrl.Model(3, dim, False, (8, 8), 4)
    p = rmrl.init(model, jax.random.key(0))
    k = jax.random.key(1)
    s = jax.random.normal(k, (7, 3))
    b = replay.Batch(s, jnp.zeros((7, dim)), jnp.ones(7), jnp.arange(7) % 2 == 0, -s)

    def reference(p):
        v = model.apply(p.value, s)[..., 0]
        vn = model.apply(p.value, -s)[..., 0]
        a, lp = rmrl.draw(model, p.actor, s, k)
        d = rmrl.distance(model, p, s, a)
        e = b.reward + 0.99 * jnp.where(b.bootstrap, vn, 0.0) - v
        e += rmrl.distance(model, p, s, b.act)
        cost = d if regret_gap == "linear" else d**2
        return (e**2 + cost * jnp.exp(lp - jax.lax.stop_gradient(lp))).mean()

    expected = jax.jit(jax.value_and_grad(reference))(p)
    actual = jax.jit(
        jax.value_and_grad(
            lambda x: rmrl.loss(model, x, b, k, 0.99, "single", regret_gap=regret_gap)[
                0
            ]
        )
    )(p)
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(x, y, rtol=3e-4, atol=3e-6)

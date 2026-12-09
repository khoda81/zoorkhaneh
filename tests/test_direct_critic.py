"""Direct discrete Q has the same RMRL loss without squared features."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import replay, rmrl


@pytest.mark.parametrize("mode", ["exact", "single-exact", "single", "double"])
@pytest.mark.parametrize("detach", [False, True])
def test_direct_critic_reference(mode, detach):
    m = rmrl.Model(2, 3, True, (4,), critic="direct")
    p = rmrl.init(m, jax.random.key(0))
    assert p.value == () and p.anchor == ()
    s = jnp.array([[0.2, -0.3], [0.8, 0.1]])
    batch = replay.Batch(
        s, jnp.array([0, 2]), jnp.array([1.0, -1.0]), jnp.array([True, False]), -s
    )
    key = jax.random.key(1)

    def ref(p):
        q = m.apply(p.feature, s)
        vn = m.apply(p.feature, -s).max(-1)
        if detach:
            vn = jax.lax.stop_gradient(vn)
        d = q.max(-1, keepdims=True) - q
        e = (
            batch.reward
            + 0.99 * jnp.where(batch.bootstrap, vn, 0.0)
            - q[jnp.arange(2), batch.act]
        )
        if mode in ("exact", "single-exact"):
            probs = jax.nn.softmax(m.apply(p.actor[0], s))
            gap = (
                (probs * d).sum(-1) ** 2 if mode == "exact" else (probs * d**2).sum(-1)
            )
        elif mode == "single":
            a, lp = rmrl.draw(m, p.actor, s, key)
            gap = d[jnp.arange(2), a] ** 2 * jnp.exp(lp - jax.lax.stop_gradient(lp))
        else:
            a, b, lp, lq = rmrl.draw_pair(m, p.actor, s, key)
            score = lp + lq
            gap = (
                d[jnp.arange(2), a]
                * d[jnp.arange(2), b]
                * jnp.exp(score - jax.lax.stop_gradient(score))
            )
        return jnp.mean(e**2 + gap)

    x, gx = jax.value_and_grad(ref)(p)
    y, gy = jax.value_and_grad(
        lambda p: rmrl.loss(m, p, batch, key, 0.99, mode, detach_value=detach)[0]
    )(p)
    np.testing.assert_allclose(x, y, rtol=1e-6)
    for a, b in zip(jax.tree.leaves(gx), jax.tree.leaves(gy)):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)


def test_direct_critic_can_escape_equal_q():
    m = rmrl.Model(2, 2, True, (4,), critic="direct")
    p = rmrl.init(m, jax.random.key(0))
    p = p._replace(feature=jax.tree.map(jnp.zeros_like, p.feature))
    s = jnp.zeros((1, 2))
    batch = replay.Batch(s, jnp.array([0]), jnp.ones(1), jnp.array([False]), s)
    grad = jax.grad(
        lambda p: rmrl.loss(m, p, batch, jax.random.key(1), 0.99, "single-exact")[0]
    )(p)
    np.testing.assert_allclose(grad.feature.affine[-1][1], [-2.0, 0.0])


def test_direct_continuous_rejected():
    with pytest.raises(ValueError, match="discrete"):
        rmrl.init(rmrl.Model(2, 1, False, critic="direct"), jax.random.key(0))

"""Numerical reference from the original a95f169 implementation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import replay, rmrl


def reference_score_product(d1, d2, lp1, lp2):
    lp = lp1 + lp2
    return d1 * d2 * jnp.exp(lp - jax.lax.stop_gradient(lp))


def reference_loss(model, params, batch, key, gamma, mode="double"):
    """Joint full gradient of the Bellman residual + current-state gap."""
    s, a, r, bootstrap, sn = batch
    v = model.apply(params.value, s)[..., 0]
    vn = model.apply(params.value, sn)[..., 0]
    e = (
        r
        + gamma * jnp.where(bootstrap, vn, 0.0)
        - v
        + rmrl.distance(model, params, s, a)
    )
    if mode == "exact":
        if not model.discrete:
            raise ValueError("exact gap only supports discrete actions")
        p = jax.nn.softmax(model.apply(params.actor[0], s))
        gap = jnp.square((p * rmrl.all_distances(model, params, s)).sum(-1))
    elif mode == "double":
        k1, k2 = jax.random.split(key)
        b1, lp1 = rmrl.draw(model, params.actor, s, k1)
        b2, lp2 = rmrl.draw(model, params.actor, s, k2)
        d1 = rmrl.distance(model, params, s, b1)
        d2 = rmrl.distance(model, params, s, b2)
        gap = reference_score_product(d1, d2, lp1, lp2)
    else:
        raise ValueError("unknown gap mode")
    bellman = jnp.square(e).mean()
    actor_gap = gap.mean()
    total = bellman + actor_gap
    return total, {"loss": total, "bellman_loss": bellman, "actor_gap_loss": actor_gap}


@pytest.mark.parametrize(
    "discrete,dim,mode",
    [
        (True, 2, "double"),
        (True, 4, "double"),
        (True, 4, "exact"),
        (False, 1, "double"),
        (False, 3, "double"),
        (False, 6, "double"),
    ],
)
@pytest.mark.parametrize("gamma", [0.0, 0.99, 1.0])
def test_loss_and_full_gradient_match_reference(discrete, dim, mode, gamma):
    model = rmrl.Model(5, dim, discrete, (16, 16), 8)
    key, kp, ks, kn, ka, kr = jax.random.split(jax.random.key(42), 6)
    p = rmrl.init(model, kp)
    s = jax.random.normal(ks, (17, 5))
    sn = jax.random.normal(kn, s.shape)
    a = (
        jax.random.randint(ka, (17,), 0, dim)
        if discrete
        else jax.random.uniform(ka, (17, dim), minval=-1.0, maxval=1.0)
    )
    b = replay.Batch(s, a, jax.random.normal(kr, (17,)), jnp.arange(17) % 3 != 0, sn)

    def run(fn):
        return jax.jit(
            jax.value_and_grad(
                lambda p: fn(model, p, b, key, gamma, mode), has_aux=True
            )
        )(p)

    actual, expected = run(rmrl.loss), run(reference_loss)
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(x, y, rtol=3e-4, atol=3e-6)


@pytest.mark.parametrize(
    "discrete,dim", [(True, 4), (False, 1), (False, 3), (False, 6)]
)
def test_draw_pair_preserves_draws(discrete, dim):
    model = rmrl.Model(5, dim, discrete, (16, 16), 8)
    p = rmrl.init(model, jax.random.key(3))
    s = jax.random.normal(jax.random.key(4), (31, 5))
    key = jax.random.key(5)
    k1, k2 = jax.random.split(key)
    a, lp = rmrl.draw(model, p.actor, s, k1)
    b, lq = rmrl.draw(model, p.actor, s, k2)
    for x, y in zip(rmrl.draw_pair(model, p.actor, s, key), (a, b, lp, lq)):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import rmrl, simplex


def test_projection_and_revival():
    p = simplex.project(jnp.array([[-10.0, 4.0, 1.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(p, [[0, 1, 0], [1 / 3] * 3], atol=1e-6)
    d = jnp.array([0.0, 1.0, 2.0])
    v = simplex.velocity(p[0], d, jnp.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(v, [1.5, -1.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        simplex.velocity(jnp.array([1.0, 0.0, 0.0]), d, jnp.array([0.0, 1.0, 0.0])), 0.0
    )


def test_tangent_matches_active_set_reference():
    rng = np.random.default_rng(42)
    for _ in range(30):
        p = rng.random(5) * rng.integers(0, 2, 5)
        p[0] += 1
        p /= p.sum()
        w = rng.normal(size=5)
        free = p > 0
        candidates = []
        for bits in itertools.product((False, True), repeat=5):
            active = free | np.array(bits)
            v = np.where(active, w - w[active].mean(), 0)
            if np.all(v[~free] >= -1e-10):
                candidates.append(v)
        expected = min(candidates, key=lambda v: np.sum((v - w) ** 2))
        np.testing.assert_allclose(
            simplex.tangent(jnp.array(p), jnp.array(w)), expected, atol=1e-6
        )


def test_dissipation_and_surrogate_gradient():
    p = jnp.array([[0.9, 0.0, 0.1], [0.0, 1.0, 0.0]])
    d = jnp.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    rho = jnp.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    r = simplex.replay_transfer(p, d, rho)
    v = simplex.velocity(p, d, rho)
    h = -(d**2 * r).sum(-1)
    np.testing.assert_allclose(r.sum(-1), 0.0, atol=1e-6)
    assert np.all(
        np.asarray((d**2 * v).sum(-1)) <= -np.asarray(((v - r) ** 2).sum(-1) + h) + 1e-6
    )
    g_actor, g_critic = jax.jit(
        jax.grad(lambda x, y: simplex.gap_surrogate(x, y, rho).sum(), argnums=(0, 1))
    )(p, d)
    np.testing.assert_allclose(g_actor, -v, atol=1e-6)
    np.testing.assert_allclose(g_critic, 2 * p * d, atol=1e-6)


def test_empirical_conditional_replay():
    s = jnp.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    a = jnp.array([0, 1, 2, 1])
    np.testing.assert_allclose(
        simplex.empirical_replay_prob(s, a, 3, jnp.float32),
        [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0], [0, 0, 1], [1 / 3, 2 / 3, 0]],
        atol=1e-6,
    )
    key = jax.random.key(0)
    model = rmrl.Model(2, 3, True, (4,), critic="direct", policy="simplex-transfer")
    batch = (s, a, jnp.zeros(4), jnp.ones(4, bool), s)
    _, metrics = rmrl.loss(
        model, rmrl.init(model, key), batch, key, 0.99, "single-exact"
    )
    assert metrics["replay_multi_action_rate"] == 0.75


@pytest.mark.parametrize(
    "policy, magnitude", [("simplex", 0.5), ("simplex-transfer", 1.5)]
)
def test_joint_direct_gradient_and_sampling(policy, magnitude):
    model = rmrl.Model(2, 3, True, (4,), critic="direct", policy=policy)
    params = rmrl.init(model, jax.random.key(0))

    def constant(net, bias):
        net = jax.tree.map(jnp.zeros_like, net)
        w, _ = net.affine[-1]
        return net._replace(affine=(*net.affine[:-1], (w, jnp.array(bias))))

    params = params._replace(
        actor=(constant(params.actor[0], [0.0, 2.0, 0.0]),),
        feature=constant(params.feature, [2.0, 1.0, 0.0]),
    )
    s = jnp.zeros((2, 2))
    batch = (s, jnp.zeros(2, jnp.int32), jnp.full(2, 2.0), jnp.zeros(2, bool), s)
    key = jax.random.key(1)
    p = rmrl.policy_probabilities(model, params.actor, s)
    np.testing.assert_allclose(p, [[0, 1, 0], [0, 1, 0]])
    a, lp = jax.jit(lambda k: rmrl.draw(model, params.actor, s, k))(key)
    np.testing.assert_array_equal(a, [1, 1])
    np.testing.assert_allclose(lp, 0)
    g = jax.jit(
        jax.grad(lambda x: rmrl.loss(model, x, batch, key, 0.99, "single-exact")[0])
    )(params)
    np.testing.assert_allclose(
        g.actor[0].affine[-1][1], [-magnitude, magnitude, 0.0], atol=1e-6
    )
    # Bellman residual is zero. Only the original squared gap moves the critic.
    np.testing.assert_allclose(g.feature.affine[-1][1], [2.0, -2.0, 0.0], atol=1e-6)


def test_simplex_rejects_continuous_and_sampled_gap():
    with pytest.raises(ValueError, match="discrete"):
        rmrl.Model(2, 1, False, policy="simplex-transfer")
    model = rmrl.Model(2, 3, True, policy="simplex")
    with pytest.raises(ValueError, match="single-exact"):
        rmrl.loss(model, None, None, None, 0.99, "single")

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from zoorkhaneh import replay, rmrl, learner


def test_score_product_expected_joint_gradient():
    logits = jnp.array([.7, -.2, .4])
    d = jnp.array([0., .4, 2.])
    def exact(l, d):
        return (jax.nn.softmax(l) * d).sum()**2
    def estimator(l, d):
        lp = jax.nn.log_softmax(l)
        p = jax.lax.stop_gradient(jnp.exp(lp))
        return sum(p[i]*p[j]*rmrl.score_product(d[i], d[j], lp[i], lp[j])
                   for i in range(3) for j in range(3))
    np.testing.assert_allclose(exact(logits, d), estimator(logits, d), rtol=1e-6)
    for x, y in zip(jax.grad(exact, (0, 1))(logits, d),
                    jax.grad(estimator, (0, 1))(logits, d)):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)


def test_current_gap_survives_terminal_and_zero_discount():
    model = rmrl.Model(3, 3, True)
    p = rmrl.init(model, jax.random.key(0))
    k = jax.random.key(1)
    s = jax.random.normal(k, (32, 3))
    b = replay.Batch(s, jnp.arange(32)%3, jnp.ones(32),
                     jnp.zeros(32, bool), s+100.)
    for mode in ("exact", "double", "single", "single-exact"):
        def objective(p, batch, gamma):
            return rmrl.loss(model, p, batch, k, gamma, mode)
        x, m = objective(p, b, .99)
        y, n = objective(p, b._replace(next_obs=s-100.), 0.)
        np.testing.assert_allclose(x, y, rtol=1e-6)
        np.testing.assert_allclose(m["actor_gap_loss"], n["actor_gap_loss"])
        g = jax.grad(lambda p: objective(p, b, 0.)[0])(p)
        assert float(optax.global_norm(g.actor)) > 0


@pytest.mark.parametrize("mode", ["double", "single"])
def test_continuous_anchor_and_updates(mode):
    model = rmrl.Model(3, 2, False, (8, 8), 4)
    opt = optax.adam(.003)
    state = learner.init(model, opt, jax.random.key(42))
    s = jnp.ones((2, 3))
    mu = jnp.tanh(rmrl.mlp(state.params.anchor, s))
    np.testing.assert_allclose(rmrl.distance(model, state.params, s, mu), 0.)
    memory = replay.init(s, 12, (2,))
    memory = replay.append(memory, replay.Step(jnp.zeros((2, 2)), jnp.ones(2),
                           s*2, jnp.zeros(2, bool), jnp.zeros(2, bool), s*2))
    update = learner.compile_updates(model, opt, .99, 16, 2, mode)
    new, metrics = update(state, memory)
    assert all(np.isfinite(float(x)) for x in metrics.values())
    assert float(optax.global_norm(jax.tree.map(lambda a,b: a-b,
                                                new.params, state.params))) > 0


def test_actor_sample_bounds():
    model = rmrl.Model(3, 2, False, (8, 8), 4)
    p = rmrl.init(model, jax.random.key(0))
    a, lp = rmrl.draw(model, p.actor, jnp.ones((64, 3)), jax.random.key(3))
    assert a.shape == (64, 2) and lp.shape == (64,)
    assert np.isfinite(lp).all() and (np.abs(a) <= 1.).all()

def test_single_expected_joint_gradient():
    logits = jnp.array([.7, -.2, .4])
    d = jnp.array([0., .4, 2.])
    def exact(l, d):
        return (jax.nn.softmax(l) * d**2).sum()
    def estimator(l, d):
        lp = jax.nn.log_softmax(l)
        p = jax.lax.stop_gradient(jnp.exp(lp))
        return (p * rmrl.score_square(d, lp)).sum()
    np.testing.assert_allclose(exact(logits, d), estimator(logits, d), rtol=1e-6)
    for x, y in zip(jax.grad(exact, (0, 1))(logits, d),
                    jax.grad(estimator, (0, 1))(logits, d)):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)


def test_single_exact_differs_by_regret_variance():
    model = rmrl.Model(3, 4, True, (8, 8))
    p = rmrl.init(model, jax.random.key(42))
    s = jax.random.normal(jax.random.key(0), (12, 3))
    batch = replay.Batch(s, jnp.arange(12) % 4, jnp.ones(12),
                         jnp.ones(12, bool), s + .1)
    key = jax.random.key(3)
    def variance(p):
        d = rmrl.all_distances(p, s)
        probs = jax.nn.softmax(rmrl.mlp(p.actor[0], s))
        return ((probs * d**2).sum(-1) - (probs * d).sum(-1)**2).mean()
    def difference(p):
        return (rmrl.loss(model, p, batch, key, .99, "single-exact")[0] -
                rmrl.loss(model, p, batch, key, .99, "exact")[0])
    x, gx = jax.value_and_grad(difference)(p)
    y, gy = jax.value_and_grad(variance)(p)
    np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6)
    for a, b in zip(jax.tree.leaves(gx), jax.tree.leaves(gy)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("discrete,dim", [(True, 4), (False, 1), (False, 3)])
def test_single_full_gradient_matches_unbatched_reference(discrete, dim):
    model = rmrl.Model(3, dim, discrete, (8, 8), 4)
    key = jax.random.key(1)
    p = rmrl.init(model, key)
    s = jax.random.normal(jax.random.key(2), (16, 3))
    a = (jnp.arange(16) % dim if discrete else
         jax.random.uniform(jax.random.key(3), (16, dim), minval=-1., maxval=1.))
    batch = replay.Batch(s, a, jnp.arange(16, dtype=jnp.float32)/16,
                         jnp.arange(16)%2 == 0, s+.3)
    def reference(p):
        v = rmrl.mlp(p.value, s)[..., 0]
        vn = rmrl.mlp(p.value, batch.next_obs)[..., 0]
        e = batch.reward + .99 * jnp.where(batch.bootstrap, vn, 0.) - v
        e += rmrl.distance(model, p, s, a)
        b, lp = rmrl.draw(model, p.actor, s, key)
        d = rmrl.distance(model, p, s, b)
        return (e**2 + d**2 * jnp.exp(lp - jax.lax.stop_gradient(lp))).mean()
    f = lambda p: rmrl.loss(model, p, batch, key, .99, "single")[0]
    x, gx = jax.jit(jax.value_and_grad(f))(p)
    y, gy = jax.jit(jax.value_and_grad(reference))(p)
    np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(gx), jax.tree.leaves(gy)):
        np.testing.assert_allclose(a, b, rtol=3e-4, atol=3e-6)

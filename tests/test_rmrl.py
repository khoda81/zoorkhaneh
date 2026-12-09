import jax
import jax.numpy as jnp
import numpy as np
import optax

from zoorkhaneh import learner, replay, rmrl


def test_score_product_expected_joint_gradient():
    logits = jnp.array([0.7, -0.2, 0.4])
    d = jnp.array([0.0, 0.4, 2.0])

    def exact(l, d):
        return (jax.nn.softmax(l) * d).sum() ** 2

    def estimator(l, d):
        lp = jax.nn.log_softmax(l)
        p = jax.lax.stop_gradient(jnp.exp(lp))
        return sum(
            p[i] * p[j] * rmrl.score_product(d[i], d[j], lp[i], lp[j])
            for i in range(3)
            for j in range(3)
        )

    np.testing.assert_allclose(exact(logits, d), estimator(logits, d), rtol=1e-6)
    for x, y in zip(
        jax.grad(exact, (0, 1))(logits, d), jax.grad(estimator, (0, 1))(logits, d)
    ):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)


def test_current_gap_survives_terminal_and_zero_discount():
    model = rmrl.Model(3, 3, True)
    p = rmrl.init(model, jax.random.key(0))
    k = jax.random.key(1)
    s = jax.random.normal(k, (32, 3))
    b = replay.Batch(
        s, jnp.arange(32) % 3, jnp.ones(32), jnp.zeros(32, bool), s + 100.0
    )
    for mode in ("exact", "double"):

        def objective(p, batch, gamma, mode=mode):
            return rmrl.loss(model, p, batch, k, gamma, mode)

        x, m = objective(p, b, 0.99)
        y, n = objective(p, b._replace(next_obs=s - 100.0), 0.0)
        np.testing.assert_allclose(x, y, rtol=1e-6)
        np.testing.assert_allclose(m["actor_gap_loss"], n["actor_gap_loss"])
        g = jax.grad(lambda p: objective(p, b, 0.0)[0])(p)
        assert float(optax.global_norm(g.actor)) > 0


def test_continuous_anchor_and_updates():
    model = rmrl.Model(3, 2, False, (8, 8), 4)
    opt = optax.adam(0.003)
    state = learner.init(model, opt, jax.random.key(42))
    s = jnp.ones((2, 3))
    mu = jnp.tanh(model.apply(state.params.anchor, s))
    np.testing.assert_allclose(rmrl.distance(model, state.params, s, mu), 0.0)
    memory = replay.init(s, 12, (2,))
    memory = replay.append(
        memory,
        replay.Step(
            jnp.zeros((2, 2)),
            jnp.ones(2),
            s * 2,
            jnp.zeros(2, bool),
            jnp.zeros(2, bool),
            s * 2,
        ),
    )
    update = learner.compile_updates(model, opt, 0.99, 16, 2, "double")
    new, metrics = update(state, memory)
    assert all(np.isfinite(float(x)) for x in metrics.values())
    assert (
        float(
            optax.global_norm(
                jax.tree.map(lambda a, b: a - b, new.params, state.params)
            )
        )
        > 0
    )


def test_actor_sample_bounds():
    model = rmrl.Model(3, 2, False, (8, 8), 4)
    p = rmrl.init(model, jax.random.key(0))
    a, lp = rmrl.draw(model, p.actor, jnp.ones((64, 3)), jax.random.key(3))
    assert a.shape == (64, 2) and lp.shape == (64,)
    assert np.isfinite(lp).all() and (np.abs(a) <= 1.0).all()

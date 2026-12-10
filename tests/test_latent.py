"""Reference checks for latent residuals, evidence and publication."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import actor_io, collector, latent, replay, rmrl
from zoorkhaneh.config import TrainConfig, parse_config


def test_residual_keeps_same_world_and_masks_terminal():
    q = jnp.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]])
    qn = jnp.array([[[10., 20.], [30., 40.]], [[50., 60.], [70., 80.]]])
    a = jnp.array([0, 1])
    r = jnp.array([2., 3.])
    bootstrap = jnp.array([True, False])
    args = (a, r, bootstrap, .5)
    np.testing.assert_allclose(
        latent.residuals(q, qn, *args), [[11., 19.], [-3., -5.]]
    )
    grad = jax.grad(lambda x: latent.residuals(q, x, *args).sum())(qn)
    np.testing.assert_allclose(grad, [[[0., .5], [0., .5]], [[0., 0.], [0., 0.]]])


def test_joint_not_independent_evidence_and_logits_gradient():
    # Both worlds explain one transition, but neither explains both.
    errors = jnp.array([[0., 2.], [2., 0.]])
    logits = jnp.zeros(2)
    loss, post = latent.joint_evidence(errors, jax.nn.log_softmax(logits), 1.)
    np.testing.assert_allclose(loss, 2.)
    np.testing.assert_allclose(jnp.exp(post), [.5, .5])
    errors = jnp.array([[0., 2.], [0., 2.]])
    grad = jax.grad(
        lambda l: latent.joint_evidence(errors, jax.nn.log_softmax(l), 1.)[0]
    )(logits)
    assert grad[0] < 0 < grad[1]


def test_one_head_is_residual_learning_in_value_and_gradient():
    e = jnp.array([[1.], [-3.]])
    f = lambda e: latent.joint_evidence(e, jnp.zeros(1), .7)[0]
    np.testing.assert_allclose(f(e), jnp.mean(e**2), rtol=1e-6)
    np.testing.assert_allclose(jax.grad(f)(e), jax.grad(lambda x: (x**2).mean())(e))


@pytest.mark.parametrize("architecture,obs_dim", [("silu", 4), ("cnn", 1024)])
@pytest.mark.parametrize("objective", ["residual", "evidence"])
def test_model_jit_and_snapshot(tmp_path, architecture, obs_dim, objective):
    m = rmrl.Model(
        obs_dim, 3, True, (8, 8), critic="latent", architecture=architecture,
        hypotheses=4, latent_loss=objective,
    )
    p = rmrl.init(m, jax.random.key(0))
    assert p.value == p.anchor == () and not jax.tree.leaves(p.feature)
    s = jax.random.normal(jax.random.key(1), (2, obs_dim))
    batch = replay.Batch(
        s, jnp.array([0, 2]), jnp.array([1., -1.]), jnp.array([True, False]), -s
    )
    f = jax.jit(jax.value_and_grad(
        lambda p: rmrl.loss(m, p, batch, jax.random.key(2), .99)[0]
    ))
    value, grads = f(p)
    assert np.isfinite(value)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(grads))
    probs = rmrl.policy_probabilities(m, p.actor, s)
    np.testing.assert_allclose(probs.sum(-1), 1., atol=1e-6)
    draw = jax.jit(lambda s: rmrl.draw(m, p.actor, s, jax.random.key(3)))(s)
    np.testing.assert_allclose(jnp.exp(draw.log_prob), probs[jnp.arange(2), draw.action])
    np.testing.assert_array_equal(rmrl.greedy(m, p.actor, s), latent.mean_q(m, p.actor, s).argmax(-1))
    path = tmp_path / "actor.npz"
    actor_io.save(path, "example-v0", m, collector.ActorSnapshot(7, p.actor))
    restored = actor_io.load(path, jax.devices("cpu")[0])
    assert restored.model == m
    np.testing.assert_allclose(rmrl.policy_probabilities(m, restored.snapshot.actor, s), probs)


def test_cli_and_continuous_rejection():
    args = parse_config(TrainConfig, [
        "--critic", "latent", "--hypotheses", "4", "--latent-loss", "residual",
        "--evidence-beta", ".5",
    ])
    m = args.model(4, 2, True, critic=args.critic, hypotheses=args.hypotheses,
                   latent_loss=args.latent_loss, evidence_beta=args.evidence_beta)
    assert (m.hypotheses, m.latent_loss, m.evidence_beta) == (4, "residual", .5)
    with pytest.raises(ValueError, match="discrete"):
        rmrl.Model(4, 2, False, critic="latent")

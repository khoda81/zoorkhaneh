"""Gaussian latent residual reference and runtime checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zoorkhaneh import actor_io, collector, latent, replay, rmrl
from zoorkhaneh.config import TrainConfig, parse_config


@pytest.mark.parametrize("architecture,obs_dim", [("silu", 4), ("cnn", 1024)])
@pytest.mark.parametrize("latent_dim", [0, 1, 3])
def test_full_residual_and_actor(architecture, obs_dim, latent_dim, tmp_path):
    m = rmrl.Model(obs_dim, 3, True, (8, 8), critic="latent",
                   architecture=architecture, latent_dim=latent_dim)
    p = rmrl.init(m, jax.random.key(0))
    assert p.value == p.anchor == () and not jax.tree.leaves(p.feature)
    assert len(p.actor) == 1
    s = jax.random.normal(jax.random.key(1), (2, obs_dim))
    batch = replay.Batch(s, jnp.array([0, 2]), jnp.array([1., -1.]),
                         jnp.array([True, False]), -s)
    key = jax.random.key(2)
    z = latent.sample_z(m, s, key)

    def reference(p):
        q = latent.q_values(m, p.actor[0], s, z)
        qn = latent.q_values(m, p.actor[0], -s, z)
        return jnp.mean((batch.reward + .99 * jnp.where(batch.bootstrap, qn.max(-1), 0.)
                         - q[jnp.arange(2), batch.act])**2)

    actual = jax.jit(jax.value_and_grad(lambda p: rmrl.loss(m, p, batch, key, .99)[0]))
    x, gx = actual(p)
    y, gy = jax.value_and_grad(reference)(p)
    np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(gx), jax.tree.leaves(gy)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)
    act = jax.jit(lambda s: rmrl.sample_action(m, p.actor, s, key))(s)
    np.testing.assert_array_equal(act, latent.q_values(m, p.actor[0], s, z).argmax(-1))
    probs = rmrl.policy_probabilities(m, p.actor, s)
    np.testing.assert_allclose(probs.sum(-1), 1., atol=1e-6)
    np.testing.assert_array_equal(rmrl.greedy(m, p.actor, s), latent.mean_q(m, p.actor[0], s).argmax(-1))
    path = tmp_path / "actor.npz"
    actor_io.save(path, "example-v0", m, collector.ActorSnapshot(7, p.actor))
    restored = actor_io.load(path, jax.devices("cpu")[0])
    assert restored.model == m
    np.testing.assert_array_equal(rmrl.sample_action(m, restored.snapshot.actor, s, key), act)


def test_terminal_and_successor_gradients():
    q = jnp.array([[1., 2.], [3., 4.]])
    qn = jnp.array([[10., 20.], [30., 40.]])
    args = (jnp.array([0, 1]), jnp.array([2., 3.]), jnp.array([True, False]), .5)
    np.testing.assert_allclose(latent.residuals(q, qn, *args), [11., -1.])
    grad = jax.grad(lambda x: latent.residuals(q, x, *args).sum())(qn)
    np.testing.assert_allclose(grad, [[0., .5], [0., 0.]])


def test_cli_and_continuous_rejection():
    args = parse_config(TrainConfig, ["--critic", "latent", "--latent-dim", "0"])
    assert args.critic == "latent" and args.latent_dim == 0
    with pytest.raises(ValueError, match="discrete"):
        rmrl.Model(4, 2, False, critic="latent")


@pytest.mark.parametrize("mutable", [False, True])
def test_runtime(mutable, tmp_path):
    from zoorkhaneh.train import train

    args = TrainConfig(
        device="cpu", envs=2, steps=64, capacity=128, batch_size=8,
        warmup=8, collect_chunk=4, update_chunk=2, hidden=(8, 8),
        critic="latent", mutable_replay=mutable, epsilon=0.,
        eval_episodes=0, actor_path=str(tmp_path / "actor.npz"),
    )
    result = train(args, lambda _: None)
    assert result["updates"] > 0
    assert np.isfinite(result["train/loss"])
    assert result["train/actor_grad_norm"] == 0.
    assert result["train/critic_grad_norm"] > 0.
    assert actor_io.load(args.actor_path, jax.devices("cpu")[0]).model.critic == "latent"

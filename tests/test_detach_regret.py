"""Detach only the policy-to-critic gradient, not the residual target."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from zoorkhaneh import replay, rmrl, learner
from zoorkhaneh.train import parser, train


@pytest.mark.parametrize("discrete,mode", [
    (True, "double"), (True, "exact"), (True, "single"),
    (True, "single-exact"), (False, "double"), (False, "single"),
])
def test_gradient_partition(discrete, mode):
    dim = 3 if discrete else 2
    model = rmrl.Model(4, dim, discrete, (8, 8), 4)
    kp, ks, kn, ka, kr, key = jax.random.split(jax.random.key(42), 6)
    p = rmrl.init(model, kp)
    s = jax.random.normal(ks, (24, 4))
    sn = jax.random.normal(kn, s.shape)
    a = (jax.random.randint(ka, (24,), 0, dim) if discrete else
         jax.random.uniform(ka, (24, dim), minval=-1., maxval=1.))
    b = replay.Batch(s, a, jax.random.normal(kr, (24,)),
                     jnp.arange(24) % 3 != 0, sn)

    def loss(p, detach):
        return rmrl.loss(model, p, b, key, .99, mode, detach_regret=detach)
    run = lambda detach: jax.jit(jax.value_and_grad(
        lambda p: loss(p, detach), has_aux=True))(p)
    (v_joint, m_joint), g_joint = run(False)
    (v_det, m_det), g_det = run(True)
    for x, y in zip(jax.tree.leaves((v_joint, m_joint)),
                    jax.tree.leaves((v_det, m_det))):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)
    for x, y in zip(jax.tree.leaves(g_joint.actor),
                    jax.tree.leaves(g_det.actor)):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)

    # Independent, unbatched reference for the full Bellman derivative.
    def bellman(p):
        v = rmrl.mlp(p.value, s)[..., 0]
        vn = rmrl.mlp(p.value, sn)[..., 0]
        e = b.reward + .99 * jnp.where(b.bootstrap, vn, 0.) - v
        e += rmrl.distance(model, p, s, a)
        return jnp.square(e).mean()

    g_ref = jax.jit(jax.grad(bellman))(p)
    for x, y in zip(jax.tree.leaves(g_det[1:]), jax.tree.leaves(g_ref[1:])):
        np.testing.assert_allclose(x, y, rtol=3e-4, atol=3e-6)

    g_gap = jax.grad(lambda p: loss(p, True)[1]["actor_gap_loss"])(p)
    assert float(optax.global_norm(g_gap[1:])) == 0.
    assert float(optax.global_norm(g_det.actor)) > 0.
    assert float(optax.global_norm(g_det.value)) > 0.
    assert float(optax.global_norm(g_det.feature)) > 0.
    if not discrete:
        assert float(optax.global_norm(g_det.anchor)) > 0.
    delta = jax.tree.map(lambda x, y: x-y, g_joint[1:], g_det[1:])
    assert float(optax.global_norm(delta)) > 0.


def test_detached_compiled_update():
    model = rmrl.Model(3, 2, False, (8, 8), 4)
    opt = optax.sgd(.003)
    state = learner.init(model, opt, jax.random.key(1))
    s = jnp.ones((2, 3))
    memory = replay.init(s, 12, (2,))
    memory = replay.append(memory, replay.Step(jnp.zeros((2, 2)),
                           jnp.ones(2), s*2, jnp.zeros(2, bool),
                           jnp.zeros(2, bool), s*2))
    update = learner.compile_updates(model, opt, .99, 16, 2, "single",
                                     detach_regret=True)
    new, metrics = update(state, memory)
    assert all(np.isfinite(float(x)) for x in metrics.values())
    assert float(optax.global_norm(jax.tree.map(
        lambda x,y: x-y, new.params, state.params))) > 0.


def test_detached_runtime():
    args = parser().parse_args(["--device", "cpu", "--envs", "2",
                                "--steps", "64", "--capacity", "128",
                                "--batch-size", "8", "--warmup", "8",
                                "--collect-chunk", "4", "--update-chunk", "2",
                                "--hidden", "8", "8", "--eval-episodes", "0",
                                "--mode", "single", "--detach-regret"])
    assert args.detach_regret
    result = train(args, lambda _: None)
    assert result["env_steps"] == 64 and result["updates"] > 0

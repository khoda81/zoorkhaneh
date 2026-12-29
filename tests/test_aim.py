"""Cross-check the structured learner against literally removing each equation."""

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from zoorkhaneh import actor_io
from zoorkhaneh.algorithms.aim import Prior, equations, sample_context
from zoorkhaneh.collectors.gymnasium import ActorSnapshot
from zoorkhaneh.engine import learner, replay
from zoorkhaneh.experience import EMPTY, LINKED, TERMINAL, TemporalBatch
from zoorkhaneh.model import ModelSpec


def example():
    # The first window crosses a reset. The second has a gap and a live tail.
    batch = TemporalBatch(
        jnp.zeros((2, 5, 1)),
        jnp.array([[0, 1, 0, 1], [1, -1, 0, 0]], jnp.int32),
        jnp.array([[0.7, 0.3, -1, 1], [0.2, jnp.nan, 0, 0.1]]),
        jnp.array(
            [[LINKED, TERMINAL, LINKED, LINKED], [LINKED, EMPTY, LINKED, LINKED]],
            jnp.uint8,
        ),
    )
    rng = np.random.default_rng(42)
    prior = Prior(
        jnp.array([[[0.0, 0.5]] * 5, [[-0.1, 0.8]] * 5]),
        jnp.asarray(rng.normal(size=(2, 5, 2, 3))) / 2,
        jnp.asarray(rng.uniform(0.3, 1.3, size=(2, 5, 2))),
    )
    return batch, prior


def design(batch, prior, p):
    # Dense reference identifies coordinates by (window, time, action).
    valid = np.asarray(batch.valid)
    H = np.zeros((valid.sum(), *prior.mean.shape))
    for row, (b, t) in enumerate(zip(*np.where(valid), strict=True)):
        H[row, b, t, int(batch.act[b, t])] = 1
        if batch.bootstrap[b, t]:
            H[row, b, t + 1, int(prior.mean[b, t + 1].argmax())] = -(1 - p)
    return jnp.asarray(H.reshape(len(H), -1)), batch.reward[valid]


def brute_force(prior, H, rewards):
    F = prior.features.reshape(H.shape[1], -1)
    K = F @ F.T + jnp.diag(prior.variance.ravel())
    C = H @ K @ H.T
    m = H @ prior.mean.ravel()
    keep = np.where(~np.eye(len(H), dtype=bool))[1].reshape(len(H), -1)

    def remove(i, others):
        w = jnp.linalg.solve(C[jnp.ix_(others, others)], C[others, i])
        mu = m[i] + w @ (rewards[others] - m[others])
        var = C[i, i] - w @ C[others, i]
        nll = (jnp.log(2 * jnp.pi * var) + (rewards[i] - mu) ** 2 / var) / 2
        return mu, var, nll

    return jax.vmap(remove)(jnp.arange(len(H)), jnp.asarray(keep))


@pytest.mark.parametrize("p", [0.0, 0.1, 1.0])
def test_masks_posterior_and_exact_constraints(p):
    batch, prior = example()
    H, rewards = design(batch, prior, p)
    eq = equations(prior, batch, p)
    pred = eq.predict(batch)
    for result, target in zip(pred, brute_force(prior, H, rewards), strict=True):
        np.testing.assert_allclose(result[batch.valid], target, atol=2e-5, rtol=2e-5)
        np.testing.assert_array_equal(result[~batch.valid], 0)

    # Reference joint posterior of the shared latent, including both windows.
    F = prior.features.reshape(H.shape[1], -1)
    U = H @ F
    C = H @ (F @ F.T + jnp.diag(prior.variance.ravel())) @ H.T
    gain = np.linalg.solve(C, U).T
    mean, scale = eq.factor()[0]
    np.testing.assert_allclose(
        mean, gain @ (rewards - H @ prior.mean.ravel()), atol=2e-5
    )
    np.testing.assert_allclose(
        scale @ scale.T, np.eye(F.shape[1]) - gain @ U, atol=2e-5
    )
    draw = sample_context(prior, batch, p, jax.random.key(42))
    np.testing.assert_allclose(H @ draw.ravel(), rewards, atol=2e-5)


def test_gradients_and_mask_invariance():
    batch, prior = example()
    H, rewards = design(batch, prior, 0.1)

    def predict(q, b):
        return equations(q, b, 0.1).predict(b)

    grad = jax.jit(jax.grad(lambda q: predict(q, batch).nll.sum()))(prior)
    reference = jax.grad(lambda q: brute_force(q, H, rewards)[2].sum())(prior)
    for x, y in zip(grad, reference, strict=True):
        np.testing.assert_allclose(x, y, atol=5e-5, rtol=5e-5)

    changed = batch._replace(reward=batch.reward.at[0, 0].add(10.0))
    before = predict(prior, batch)
    after = predict(prior, changed)
    np.testing.assert_allclose(before.mean[0, 0], after.mean[0, 0], atol=5e-6)
    np.testing.assert_allclose(before.variance, after.variance)
    assert not np.isclose(before.mean[1, 0], after.mean[1, 0])


def test_window_sampling_is_disjoint_and_wraps():
    n = 20
    memory = replay.flat_init(n, (1,), action_dtype=jnp.int32)
    memory = memory._replace(
        storage=memory.storage._replace(obs=jnp.arange(n)[:, None])
    )
    key = jax.random.key(42)
    wrapped = False
    for _ in range(10):
        key, batch = replay.sample_disjoint(memory, key, 5, 3)
        nodes = np.asarray(batch.obs[..., 0])
        assert len(np.unique(nodes)) == n
        np.testing.assert_array_equal(np.diff(nodes, axis=1) % n, 1)
        wrapped |= np.any(np.diff(nodes, axis=1) < 0)
    assert wrapped
    with pytest.raises(ValueError, match="capacity"):
        replay.sample_disjoint(memory, key, 6, 3)


def test_compiled_update_snapshot_and_empty_replay(tmp_path):
    spec = ModelSpec.from_space("zoorkhaneh.models.aim", gym.spaces.Box(-1, 1, (2,)), 2)
    policy = spec.build(jax.random.key(0), p=0.1)
    opt = optax.adam(1e-3)
    state = learner.State(
        policy, learner.init_optimizer(opt, policy), jax.random.key(17)
    )
    memory = replay.flat_init(12, (2,), action_dtype=jnp.int32)
    empty = memory._replace(
        storage=replay.Storage(
            jnp.full((12, 2), jnp.nan, jnp.float32),
            jnp.full(12, -9, jnp.int32),
            jnp.full(12, jnp.nan, jnp.float32),
        )
    )
    update = learner.compile_updates(opt, batch_size=3, chunk_size=1, temporal_size=3)
    skipped, metrics = update(state, empty)
    assert metrics["loss"] == 0
    for a, b in zip(
        jax.tree.leaves(state[:2]), jax.tree.leaves(skipped[:2]), strict=True
    ):
        np.testing.assert_array_equal(a, b)

    memory = replay.FlatReplay(
        jnp.array([LINKED, TERMINAL, EMPTY, LINKED] * 3, jnp.uint8),
        replay.Storage(
            jnp.arange(24, dtype=jnp.float32).reshape(12, 2) / 24,
            jnp.arange(12, dtype=jnp.int32) % 2,
            jnp.ones(12, jnp.float32),
        ),
    )
    _, batch = replay.sample_disjoint(memory, state.key, 3, 3)
    trained, metrics = update(state, memory)
    np.testing.assert_allclose(
        metrics["loss"], policy.loss(batch, state.key), rtol=1e-5
    )
    assert 0 < float(metrics["grad_norm"]) < float("inf")
    actor = trained.policy
    assert np.linalg.norm(actor.posterior.mean) > 0
    ref = actor.after_update(batch)
    np.testing.assert_allclose(actor.posterior.mean, ref.posterior.mean, atol=1e-5)
    # The stored posterior is inference state only. It must not leak into LOO.
    _, bind = policy.partition()
    same_weights = bind(actor.partition()[0])
    np.testing.assert_allclose(
        same_weights.predict(batch).nll, actor.predict(batch).nll
    )

    encoded = actor_io.dumps("example-v0", spec, ActorSnapshot(1, actor))
    restored = actor_io.loads(encoded, jax.devices("cpu")[0]).snapshot.actor
    obs = jnp.zeros(2, jnp.float32)
    z = actor.initial_latent(state.key)
    np.testing.assert_allclose(
        actor.action_values(obs, z)[0], restored.action_values(obs, z)[0]
    )
    m, F, v = actor.prior(obs)
    # Varying the normal coordinates must realize the full joint action covariance.
    zero = jnp.zeros(actor.latent_dim, jnp.float32)

    def at(draw):
        return actor.values_at(obs, draw)

    np.testing.assert_allclose(at(zero), m + F @ actor.posterior.mean, atol=1e-6)
    J = jax.jacfwd(at)(zero)
    shared = F @ actor.posterior.scale
    np.testing.assert_allclose(J @ J.T, shared @ shared.T + jnp.diag(v), atol=1e-6)

    # Loading a model under a different discount invalidates its conditioning set.
    from scripts.train import LoadActor, TrainerConfig, create_trainer

    path = tmp_path / "aim.npz"
    path.write_bytes(encoded)
    trainer, _, _ = create_trainer(
        TrainerConfig(
            initialization=LoadActor(path=path),
            seed=1,
            capacity=12,
            batch_size=3,
            temporal_size=3,
            p=0.25,
            lr=1e-3,
            optimizer="adam",
            device="cpu",
        )
    )
    np.testing.assert_array_equal(trainer.state.policy.posterior.mean, 0.0)


def test_single_step_structured_observation_and_padding():
    space = gym.spaces.Tuple(
        (gym.spaces.Discrete(3, start=1), gym.spaces.Box(-1, 1, (1,)))
    )
    spec = ModelSpec.from_space("zoorkhaneh.models.aim", space, 2)
    key = jax.random.key(42)
    model = spec.build(key, p=0.03)
    batch = TemporalBatch(
        (
            jnp.array([[2, 0], [0, 0]]),
            jnp.array([[[0.1], [jnp.nan]], [[jnp.nan], [jnp.nan]]]),
        ),
        jnp.array([[0], [-1]]),
        jnp.array([[1.0], [jnp.nan]]),
        jnp.array([[TERMINAL], [EMPTY]], jnp.uint8),
    )
    pred = model.predict(batch)
    m, F, v = model.prior((jnp.int32(2), jnp.array([0.1])))
    np.testing.assert_allclose(pred.mean[0, 0], m[0], atol=2e-6)
    np.testing.assert_allclose(pred.variance[0, 0], v[0] + F[0] @ F[0], rtol=2e-6)
    assert np.isfinite(pred.nll).all() and pred.nll[1, 0] == 0

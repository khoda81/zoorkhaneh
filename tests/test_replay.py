import jax
import jax.numpy as jnp
import numpy as np
import pytest
from zoorkhaneh.engine import replay as r


@pytest.mark.parametrize("mutable", [False, True])
@pytest.mark.parametrize("temporal_size", [1, 4, 12])
def test_flat_uniform_window_marginals(mutable, temporal_size):
    capacity = 6
    m = r.FlatReplay(jnp.array([3, 2, 0, 0, 3, 0], jnp.uint8),
                     r.Storage(jnp.arange(capacity, dtype=jnp.float32)[:, None],
                               jnp.arange(capacity, dtype=jnp.int32),
                               jnp.arange(capacity, dtype=jnp.float32)))
    if mutable:
        m = r.as_refs(m)
    _, batch = r.sample(m, jax.random.key(42), 12000, temporal_size)
    indices = np.asarray(batch.obs[..., 0], np.int32)
    assert indices.shape == (12000, temporal_size + 1)
    assert batch.reward.shape == (12000, temporal_size)
    np.testing.assert_array_equal(batch.reward, indices[:, :-1])
    np.testing.assert_array_equal(indices[:, 1:], (indices[:, :-1] + 1) % capacity)
    for column in indices.T:
        counts = np.bincount(column, minlength=capacity)
        assert np.all((1800 < counts) & (counts < 2200))
    np.testing.assert_array_equal(np.asarray(batch.edge), np.array([3, 2, 0, 0, 3, 0])[indices[:, :-1]])


def test_capacity_controls_allocation():
    m = r.flat_init(7, (2, 3), (), jnp.int32)
    assert m.edge.shape == (7,)
    assert m.storage.obs.shape == (7, 2, 3)
    assert m.storage.act.shape == m.storage.reward.shape == m.edge.shape
    assert not np.any(m.edge)


def test_refs_preserve_device():
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        memory = r.flat_init(4, (1,), (), jnp.int32)
    with jax.default_device(jax.devices()[0]):
        mutable = r.as_refs(memory)
        snapshot = r.snapshot_refs(mutable)
    for leaf in jax.tree.leaves(snapshot):
        assert leaf.device == cpu

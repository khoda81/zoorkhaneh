import jax
import jax.numpy as jnp
import numpy as np

from zoorkhaneh.engine import replay
from zoorkhaneh.engine.dispatch import ScanPipeline


def test_pipeline_waits_for_oldest_only_and_drains(monkeypatch):
    waited = []
    monkeypatch.setattr(jax, "block_until_ready", waited.append)
    scans = ScanPipeline()
    assert scans.submit(16, "s1", "m1") is None
    assert waited == []
    assert scans.submit(32, "s2", "m2") == (16, "s1", "m1")
    assert waited == [("s1", "m1")]
    assert scans.submit(48, "s3", "m3") == (32, "s2", "m2")
    assert waited == [("s1", "m1"), ("s2", "m2")]
    assert list(scans.drain()) == [(48, "s3", "m3")]
    assert waited == [("s1", "m1"), ("s2", "m2"), ("s3", "m3")]
    assert list(scans.drain()) == []


def test_pipeline_matches_serial_with_donated_replay():
    @jax.jit
    def update(state, memory):
        key, count = state
        key, batch = replay.sample(memory, key, 8)
        count += batch.reward.sum() + batch.obs.sum()
        return (key, count), count

    def run(pipelined):
        memory = replay.init(jnp.zeros((2, 1)), 8, action_dtype=jnp.int32)
        state = (jax.random.key(1), jnp.float32(0))
        scans = ScanPipeline()
        retired = []
        for i in range(1, 13):
            # Alternate donated insertion with sampling across ring wraparound
            # and terminal resets. Never access a donated replay handle.
            closed = jnp.array([[i % 3 == 0, i % 4 == 0]])
            chunk = replay.Step(
                jnp.zeros((1, 2), jnp.int32),
                jnp.full((1, 2), i, jnp.float32),
                jnp.full((1, 2, 1), i, jnp.float32),
                closed,
                jnp.zeros_like(closed),
                jnp.ones_like(closed),
            )
            memory = replay.append_many(memory, chunk)
            state, metrics = update(state, memory)
            if pipelined:
                completed = scans.submit(i, state, metrics)
                if completed is not None:
                    retired.append(completed)
            else:
                jax.block_until_ready((state, metrics))
                retired.append((i, state, metrics))
        retired.extend(scans.drain())
        return (
            [version for version, _, _ in retired],
            [float(metrics) for _, _, metrics in retired],
            np.asarray(jax.random.key_data(state[0])),
            float(state[1]),
            int(memory.index.size),
        )

    serial = run(False)
    pipelined = run(True)
    assert serial[:2] == pipelined[:2]
    np.testing.assert_array_equal(serial[2], pipelined[2])
    assert serial[3:] == pipelined[3:]
    assert pipelined[0] == list(range(1, 13))

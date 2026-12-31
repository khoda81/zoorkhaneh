"""Mixed-dtype wire, replay staging and loss; no Gym dependencies."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from zoorkhaneh.algorithms.aim import AIMPolicy, leave_one_out, transitions
from zoorkhaneh.engine import replay
from zoorkhaneh.engine.replay_runtime import HeadReplay, _StagedPatch
from zoorkhaneh.engine.scheduler import stage_experience
from zoorkhaneh.experience import Message, Transition
from zoorkhaneh.models.layers import EmbeddingEncoder, Linear, SumEncoder
from zoorkhaneh.observation import ObservationCodec

SPEC = {
    "vector": jax.ShapeDtypeStruct((2,), np.float32),
    "nested": (
        jax.ShapeDtypeStruct((2, 2), np.uint8),
        jax.ShapeDtypeStruct((), np.int16),
    ),
}


def obs(i):
    return {
        "vector": np.array([i, i + 0.5], np.float32),
        "nested": (np.full((2, 2), i, np.uint8), np.int16(i)),
    }


def test_codec_rejects_an_array_in_place_of_a_leaf_spec():
    with pytest.raises(TypeError, match="ShapeDtypeStruct.*ndarray"):
        ObservationCodec({"image": np.zeros((2, 2), np.uint8)})


def test_codec_canonical_order_native_dtype_and_readonly_views():
    codec = ObservationCodec(SPEC)
    assert codec.schema == ObservationCodec(dict(reversed(list(SPEC.items())))).schema
    assert codec.nbytes == 14
    x = obs(3)
    payload = codec.encode(x)
    assert payload[:6] == b"\x03\x03\x03\x03\x03\x00"
    y = codec.decode(payload)
    for a, b in zip(jax.tree.leaves(x), jax.tree.leaves(y), strict=True):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype and not b.flags.writeable
    with pytest.raises(ValueError, match="leaf mismatch"):
        codec.encode({**x, "vector": np.zeros(2, np.uint8)})
    with pytest.raises(ValueError, match="nonfinite"):
        codec.encode({**x, "vector": np.array([np.nan, 0], np.float32)})


@pytest.mark.parametrize("mutable", [False, True])
def test_staged_collision_and_gather_share_indices(mutable, monkeypatch):
    r = HeadReplay(replay.flat_init(8, SPEC, (), np.int32), seed=42, mutable=mutable)

    class Positions:
        values = iter((0, 1, 3))

        def integers(self, _):
            return next(self.values)

    monkeypatch.setattr(r._writer, "_rng", Positions())
    codec = ObservationCodec(SPEC)

    def frame(stream, i, edge):
        return (stream, codec.encode(obs(i)), edge, 0, 1.0)

    stage_experience(r, [frame(1, 10, 0), frame(2, 20, 0), frame(1, 11, 3)])
    stage_experience(r, [frame(1, 12, 3), frame(2, 21, 3)])
    first, second = r._staged
    ready = {id(second)}
    monkeypatch.setattr(_StagedPatch, "is_ready", lambda patch: id(patch) in ready)
    assert not r.commit_ready() and r.size == 0
    ready.add(id(first))
    assert r.commit_ready() and r.size == 3
    snapshot = r.snapshot()
    src = np.flatnonzero(np.asarray(snapshot.edge) & replay.LINK_BIT)
    batch = replay.gather(
        snapshot, jnp.asarray(np.stack((src, (src + 1) % r.capacity), axis=-1))
    )
    x = np.asarray(batch.obs["vector"])[..., 0]
    image, scalar = batch.obs["nested"]
    np.testing.assert_array_equal(image[..., 0, 0], x)
    np.testing.assert_array_equal(scalar, x)
    assert image.dtype == np.uint8 and scalar.dtype == np.int16
    assert sorted(map(tuple, x.tolist())) == [(10, 11), (11, 12), (20, 21)]


@jax.jit
def loss_grad(policy, batch):
    rows = transitions(batch)
    actor, _, _ = policy.condition(rows)

    def loss(encoder):
        keys = jax.vmap(encoder.encode)(rows.source)
        return leave_one_out(
            keys, rows, actor.evidence.target, policy.num_actions, policy.kernel
        )[0]

    return jax.value_and_grad(loss)(policy.encoder)


def test_structured_policy_jitted_batch_loss_and_gradient():
    leaves = jax.tree.leaves(SPEC)
    keys = jax.random.split(jax.random.key(42), len(leaves))
    layers = tuple(
        Linear.create(k, int(np.prod(x.shape)), 64)
        for k, x in zip(keys, leaves, strict=True)
    )
    policy = AIMPolicy.create(
        SumEncoder(layers), 2, p=0.01, context_size=8, kernel="spherical"
    )
    memory = HeadReplay(replay.flat_init(8, SPEC, (), np.int32), seed=0)
    memory.append(
        [(1, Message(obs(1))), (1, Message(obs(2), Transition(0, 1.0, True)))]
    )
    _, batch = replay.sample_context(memory.storage, jax.random.key(1), 4, 2)
    loss, grad = loss_grad(policy, batch)
    assert np.isfinite(loss) and all(
        np.isfinite(g).all() for g in jax.tree.leaves(grad)
    )
    latent = policy.initial_latent(jax.random.key(4))
    values, _ = jax.jit(AIMPolicy.action_values)(policy, obs(1), latent)
    assert values.shape == (2,)
    batched = jax.tree.map(lambda a, b: jnp.stack((a, b)), obs(1), obs(2))
    assert jax.jit(AIMPolicy.sample_batch)(
        policy, batched, jax.random.key(3)
    ).shape == (2,)


def test_mixed_categorical_encoder_with_existing_wire_and_replay():
    spec = {
        "direction": jax.ShapeDtypeStruct((), np.int32),
        "image": jax.ShapeDtypeStruct((2, 2), np.uint8),
    }
    codec = ObservationCodec(spec)
    cat_key, image_key, _ = jax.random.split(jax.random.key(42), 3)
    category = EmbeddingEncoder.create(cat_key, 4, 64, 7)
    image = Linear.create(image_key, 4, 64)
    encoder = SumEncoder((category, image))
    policy = AIMPolicy.create(encoder, 2, p=0.01, context_size=8, kernel="gaussian")
    x = {"direction": np.int32(7), "image": np.ones((2, 2), np.uint8)}
    y = {"direction": np.int32(8), "image": np.zeros((2, 2), np.uint8)}
    memory = HeadReplay(replay.flat_init(8, spec, (), np.int32), seed=0)
    stage_experience(
        memory, [(1, codec.encode(x), 0, 0, 0.0), (1, codec.encode(y), 2, 1, 1.0)]
    )
    memory.commit_staged()
    _, batch = replay.sample_context(memory.storage, jax.random.key(1), 4, 2)
    loss, grads = loss_grad(policy, batch)
    assert np.isfinite(loss) and all(
        np.isfinite(g).all() for g in jax.tree.leaves(grads)
    )
    expected = category.table[0] + jax.nn.silu(jnp.ones(4) @ image.weight + image.bias)
    np.testing.assert_allclose(
        jax.jit(SumEncoder.encode)(encoder, x), expected, rtol=1e-5, atol=1e-6
    )


def test_root_discrete_encoder_and_scalar_replay():
    spec = jax.ShapeDtypeStruct((), np.int32)
    codec = ObservationCodec(spec)
    enc_key, _ = jax.random.split(jax.random.key(0))
    encoder = EmbeddingEncoder.create(enc_key, 3, 64, start=-4)
    policy = AIMPolicy.create(encoder, 2, p=0.01, context_size=8, kernel="gaussian")
    memory = HeadReplay(replay.flat_init(8, spec, (), np.int32), seed=0)
    stage_experience(
        memory,
        [
            (1, codec.encode(np.int32(-4)), 0, 0, 0.0),
            (1, codec.encode(np.int32(-2)), 3, 1, 1.0),
        ],
    )
    memory.commit_staged()
    _, batch = replay.sample_context(memory.storage, jax.random.key(1), 4, 2)
    loss, grads = loss_grad(policy, batch)
    assert np.isfinite(loss) and all(
        np.isfinite(g).all() for g in jax.tree.leaves(grads)
    )
    np.testing.assert_array_equal(encoder.encode(jnp.int32(-2)), encoder.table[2])

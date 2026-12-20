"""Verify the standalone engine works without any bundled research algorithm."""

import subprocess
import sys
import textwrap


def test_engine_without_bundled_algorithms():
    code = textwrap.dedent("""
        import sys
        from dataclasses import dataclass
        from typing import NamedTuple

        import jax
        import jax.numpy as jnp
        import numpy as np
        import optax

        from zoorkhaneh.experience import Message, Transition
        from zoorkhaneh.engine import learner, replay
        from zoorkhaneh.engine.replay_runtime import HeadReplay
        from zoorkhaneh.engine.trainer import Trainer

        @dataclass(frozen=True)
        class Spec:
            def compatible(self, other):
                return self == other

        class CustomAlgorithm(NamedTuple):
            weight: jax.Array

            def loss(self, batch, key):
                error = self.weight - batch.reward
                return jnp.mean(jnp.where(batch.valid, error ** 2, 0))

        algorithm = CustomAlgorithm(jnp.zeros(()))
        optimizer = optax.sgd(.1)
        state = learner.State(algorithm, optimizer.init(algorithm), jax.random.key(42))
        memory = HeadReplay(replay.flat_init(4, (1,), (), jnp.int32), seed=42)
        trainer = Trainer(Spec(), state, optimizer, memory,
                          batch_size=16, temporal_size=3)
        memory.append([
            (1, Message(np.zeros(1, np.float32))),
            (1, Message(np.ones(1, np.float32), Transition(np.int32(0), 1., False))),
        ])
        snapshot = trainer.policy_snapshot(include_optimizer=True)
        trained, metrics = trainer.update(3)
        assert 0 < float(trained.policy.weight)
        trainer.restore_policy(snapshot)
        assert float(trainer.state.policy.weight) == 0
        assert not any(name.startswith(("zoorkhaneh.algorithms", "zoorkhaneh.models",
                                         "zoorkhaneh.collectors"))
                       for name in sys.modules)
        assert "gymnasium" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=90)

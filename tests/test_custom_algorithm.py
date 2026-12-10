"""Verify the standalone engine works without any bundled research algorithm."""

import subprocess
import sys
import textwrap


def test_engine_without_bundled_algorithms():
    code = textwrap.dedent("""
        import sys
        from dataclasses import dataclass

        import jax
        import jax.numpy as jnp
        import numpy as np
        import optax

        from zoorkhaneh.experience import Step
        from zoorkhaneh.engine import learner, replay
        from zoorkhaneh.engine.replay_runtime import ReplayRuntime
        from zoorkhaneh.engine.trainer import Policy, Trainer

        @dataclass(frozen=True)
        class Spec:
            def compatible(self, other):
                return self == other

        class CustomAlgorithm:
            def init(self, key):
                return {"weight": jnp.float32(0)}

            def loss(self, params, batch, key, gamma):
                error = params["weight"] - batch.reward
                return jnp.mean(jnp.where(batch.valid, error ** 2, 0))

        algorithm = CustomAlgorithm()
        optimizer = optax.sgd(.1)
        state = learner.init(algorithm, optimizer, jax.random.key(42))
        memory = ReplayRuntime(replay.init(jnp.zeros((1, 1)), 4, (), jnp.int32))
        trainer = Trainer(Policy(Spec(), algorithm, state.params), optimizer,
                          state.optimizer, memory, state.key, gamma=.99,
                          batch_size=16, temporal_size=3)
        memory.append(Step(
            np.zeros((2, 1), np.int32), np.ones((2, 1), np.float32),
            np.ones((2, 1, 1), np.float32), np.zeros((2, 1), bool),
            np.zeros((2, 1), bool), np.ones((2, 1), bool),
        ))
        snapshot = trainer.policy_snapshot(include_optimizer=True)
        trained, metrics = trainer.update(3)
        assert float(trained.params["weight"]) > 0
        trainer.restore_policy(snapshot)
        assert float(trainer.policy.params["weight"]) == 0
        assert not any(name.startswith(("zoorkhaneh.algorithms", "zoorkhaneh.models",
                                         "zoorkhaneh.collectors"))
                       for name in sys.modules)
        assert "gymnasium" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=90)

import jax
import jax.numpy as jnp
import numpy as np
from scripts.collect import collect
from zoorkhaneh.collectors.gymnasium import ActorSnapshot


class Env:
    def __init__(self):
        self.episode = -1

    def reset(self, *, seed=None):
        self.episode += 1
        return np.array([10 * self.episode], np.float32), {}

    def step(self, action):
        assert action == 0
        return np.array([10 * self.episode + 1], np.float32), 2.0, self.episode == 0, self.episode == 1, {}


class Stream:
    def __init__(self):
        self.messages = []

    def send(self, message):
        self.messages.append(message)


@jax.tree_util.register_static
class Policy:
    def sample_batch(self, obs, key):
        return jnp.zeros(obs.shape[0], dtype=jnp.int32)


def test_collector_terminal_and_truncated_messages_and_exact_budget():
    envs = [Env(), Env()]
    streams = [Stream(), Stream()]
    progress = []
    policy = Policy()
    count, episodes = collect(envs, streams, lambda: ActorSnapshot(7, policy),
                              steps=5, seeds=[0, 1], key=jax.random.key(42),
                              progress=lambda *args: progress.append(args))
    assert progress == [(2, 2, 7), (4, 4, 7), (5, 4, 7)]
    assert (count, episodes) == (5, 4)
    for i, stream in enumerate(streams):
        messages = stream.messages
        assert messages[0].edge is None
        assert messages[1].edge.is_terminal
        np.testing.assert_array_equal(messages[1].observation, [10])
        assert not messages[2].edge.is_terminal
        np.testing.assert_array_equal(messages[2].observation, [11])
        assert messages[3].edge is None
        np.testing.assert_array_equal(messages[3].observation, [20])
        assert len(messages) == (5 if i == 0 else 4)


def test_episode_latent_resets_per_stream_at_both_boundaries():
    @jax.tree_util.register_static
    class LatentPolicy:
        latent_dim = 1

        def sample_latents(self, key, shape, dtype):
            return jax.random.randint(key, (*shape, 1), 0, 100000).astype(dtype)

        def act(self, obs, latent):
            return latent[0].astype(jnp.int32)

    class Episodes:
        def __init__(self, length):
            self.length = length
            self.actions = []

        def reset(self, *, seed=None):
            return np.zeros(1, np.float32), {}

        def step(self, action):
            self.actions.append(action)
            n = len(self.actions)
            return np.zeros(1, np.float32), 0., n == self.length, n == 2*self.length, {}

    envs = [Episodes(2), Episodes(3)]
    policy = LatentPolicy()
    collect(envs, [Stream(), Stream()], lambda: ActorSnapshot(0, policy),
            steps=14, seeds=[0,1], key=jax.random.key(42), episode_latent=True)
    for env in envs:
        assert len(set(env.actions)) == 3
        for start in range(0, 7, env.length):
            assert len(set(env.actions[start:start+env.length])) == 1

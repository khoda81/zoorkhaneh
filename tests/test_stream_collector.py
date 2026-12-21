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
    def initial_latent(self, key):
        return ()

    def action_values(self, obs, latent):
        return jnp.zeros(1), latent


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
        def initial_latent(self, key):
            return jax.random.randint(key, (), 0, 512)

        def action_values(self, obs, latent):
            return jax.nn.one_hot(latent, 512), latent + 1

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


def test_collector_carries_structured_state_across_refresh_and_resets_per_env():
    @jax.tree_util.register_static
    class Counter:
        def initial_latent(self, key):
            return {"count": jnp.int32(0), "history": jnp.zeros(2)}

        def action_values(self, obs, latent):
            n = latent["count"]
            return jax.nn.one_hot(n, 5), {
                "count": n + 1,
                "history": latent["history"] + obs,
            }

    class Episodes:
        def __init__(self, length):
            self.length = length
            self.actions = []

        def reset(self, *, seed=None):
            return np.ones(2, np.float32), {}

        def step(self, action):
            self.actions.append(action)
            n = len(self.actions)
            return np.ones(2, np.float32), 0., n == self.length, n == 2 * self.length, {}

    envs = [Episodes(2), Episodes(3)]
    versions = iter(range(7))
    collect(envs, [Stream(), Stream()], lambda: ActorSnapshot(next(versions), Counter()),
            steps=14, seeds=[0, 1], key=jax.random.key(42))
    assert envs[0].actions == [0, 1, 0, 1, 0, 1, 2]
    assert envs[1].actions == [0, 1, 2, 0, 1, 2, 0]

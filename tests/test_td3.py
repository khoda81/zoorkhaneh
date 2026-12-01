import numpy as np
import pytest
import torch
from gymnasium import spaces

from general_q.agents import ReplayMemory, TD3, TransitionBatch


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))]


def batch(device):
    generator = torch.Generator(device=device).manual_seed(7)
    return TransitionBatch(
        torch.randn(16, 5, generator=generator, device=device),
        torch.rand(16, 2, generator=generator, device=device) * 2 - 1,
        torch.randn(16, generator=generator, device=device),
        torch.arange(16, device=device) % 3 == 0,
        torch.randn(16, 5, generator=generator, device=device),
    )


def parameters(module):
    return [p.detach().clone() for p in module.parameters()]


@pytest.mark.parametrize("device", DEVICES)
def test_delayed_updates_and_checkpoint(device, tmp_path):
    model = TD3(5, 2, hidden=(16, 8), gamma=1, device=device)
    data = batch(device)
    noise = torch.zeros_like(data.action)
    actor_before = parameters(model.actor)
    critic_before = parameters(model.critics)
    target_before = parameters(model.critics_target)
    metrics = model.update(data, noise=noise)
    assert set(metrics) == {"critic_loss"}
    assert metrics["critic_loss"].device == model.device
    assert not metrics["critic_loss"].requires_grad
    for p, q in zip(actor_before, model.actor.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    assert any(not torch.equal(p, q) for p, q in zip(critic_before, model.critics.parameters()))
    for p, q in zip(target_before, model.critics_target.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    metrics = model.update(data, noise=noise)
    assert set(metrics) == {"critic_loss", "actor_loss"}
    assert any(not torch.equal(p, q) for p, q in zip(actor_before, model.actor.parameters()))
    assert any(not torch.equal(p, q) for p, q in zip(target_before, model.critics_target.parameters()))
    for p, old, target in zip(model.critics.parameters(), target_before, model.critics_target.parameters()):
        torch.testing.assert_close(target, torch.lerp(old, p, model.tau))
    path = tmp_path / "td3.pt"
    torch.save(model.state_dict(), path)
    restored = TD3(5, 2, hidden=(16, 8), gamma=1, device=device)
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    assert restored.updates == 2
    for _ in range(2):
        a, b = model.update(data, noise=noise), restored.update(data, noise=noise)
        for key in a:
            torch.testing.assert_close(a[key], b[key])
    for name in ("actor", "critics", "actor_target", "critics_target"):
        for p, q in zip(getattr(model, name).parameters(), getattr(restored, name).parameters()):
            torch.testing.assert_close(p, q)
    for optimizer in (restored.actor_optimizer, restored.critic_optimizer):
        for state in optimizer.state.values():
            assert state["step"].device.type == ("cuda" if device == "cuda" else "cpu")


@pytest.mark.parametrize("device", DEVICES)
def test_replay_update(device):
    replay = ReplayMemory(
        spaces.Box(-np.inf, np.inf, shape=(5,), dtype=np.float32),
        spaces.Box(-1, 1, shape=(2,), dtype=np.float32),
        64, lanes=2, seed=7, device=device,
    )
    obs = torch.zeros((2, 5), device=device)
    action = torch.zeros((2, 2), device=device)
    replay.append_initial(obs)
    replay.append_step(action, [1, 2], [True, False], [False, True], obs + 1,
                       reset_observations=obs + 2)
    sample = TransitionBatch.from_replay(replay.sample(16, replace=True))
    model = TD3(5, 2, hidden=(16, 8), device=device)
    for _ in range(3):
        metrics = model.update(sample)
        assert all(torch.isfinite(value) for value in metrics.values())
    assert model.act(obs).shape == (2, 2)


def test_terminal_target_uses_only_reward():
    model = TD3(5, 2, hidden=(), gamma=1)
    data = batch("cpu")
    with torch.no_grad():
        for q in model.critics:
            for p in q.parameters():
                p.zero_()
        for q in model.critics_target:
            for p in q.parameters():
                p.zero_()
            q[-1].bias.fill_(2)
    expected = data.reward + (~data.is_terminal) * 2
    metrics = model.update(data, noise=torch.zeros_like(data.action))
    torch.testing.assert_close(metrics["critic_loss"], 2 * expected.square().mean())


@pytest.mark.parametrize("device", DEVICES)
def test_matches_sb3(device):
    """Optional reference test; install SB3 separately, not as a runtime dependency."""
    sb3 = pytest.importorskip("stable_baselines3")
    import gymnasium as gym
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.type_aliases import ReplayBufferSamples

    class Env(gym.Env):
        observation_space = spaces.Box(-np.inf, np.inf, (5,), np.float32)
        action_space = spaces.Box(-1, 1, (2,), np.float32)

    reference = sb3.TD3(
        "MlpPolicy", Env(), device=device, buffer_size=16,
        policy_kwargs={"net_arch": [16, 8], "optimizer_kwargs": {"fused": device == "cuda"}},
        gamma=1, learning_rate=1e-3, tau=0.005, policy_delay=2,
    )
    reference.set_logger(configure(format_strings=[]))
    model = TD3(5, 2, hidden=(16, 8), gamma=1, device=device)
    model.actor.load_state_dict(reference.actor.mu.state_dict())
    model.actor_target.load_state_dict(reference.actor_target.mu.state_dict())
    for i, q in enumerate(reference.critic.q_networks):
        model.critics[i].load_state_dict(q.state_dict())
    for i, q in enumerate(reference.critic_target.q_networks):
        model.critics_target[i].load_state_dict(q.state_dict())
    data = batch(device)
    sample = ReplayBufferSamples(
        observations=data.observation, actions=data.action,
        next_observations=data.new_observation,
        dones=data.is_terminal.float().reshape(-1, 1),
        rewards=data.reward.reshape(-1, 1),
    )
    reference.replay_buffer.sample = lambda *args, **kwargs: sample
    # Both sides consume the same Gaussian noise for each update.
    for seed in range(8):
        torch.manual_seed(seed)
        noise = torch.empty_like(data.action).normal_(0, model.target_noise)
        torch.manual_seed(seed)
        reference.train(gradient_steps=1, batch_size=len(data.reward))
        metrics = model.update(data, noise=noise)
        for key, value in metrics.items():
            assert float(value) == pytest.approx(reference.logger.name_to_value["train/" + key], abs=2e-6, rel=2e-5)
        for a, b in (
            (model.actor, reference.actor.mu),
            (model.actor_target, reference.actor_target.mu),
            (model.critics, nn_list(reference.critic.q_networks)),
            (model.critics_target, nn_list(reference.critic_target.q_networks)),
        ):
            for p, q in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(p, q, atol=2e-6, rtol=2e-5)


def nn_list(networks):
    return torch.nn.ModuleList(networks)

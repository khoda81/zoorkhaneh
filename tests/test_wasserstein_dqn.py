import torch
from torch import nn

from general_q.agents.td3 import TransitionBatch
from general_q.agents.wasserstein_dqn import WassersteinDQN


class Table(nn.Module):
    def __init__(self):
        super().__init__()
        # Two states, two actions; final dimension is mean, signed scale.
        self.values = nn.Parameter(torch.tensor([
            [[1., 2.], [0., 0.]],
            [[4., 1.], [3., 9.]],
        ]))

    def forward(self, x):
        return self.values[x[..., 0].long(), x[..., 1].long()]


def example(terminal=False):
    agent = WassersteinDQN(1, 1, hidden=(), gamma=0.5)
    agent.model = Table()
    batch = TransitionBatch(
        torch.tensor([[0.]]), torch.tensor([[0.]]), torch.tensor([1.]),
        torch.tensor([terminal]), torch.tensor([[1.]]),
    )
    return agent, batch, torch.tensor([[0.], [1.]])


def test_full_gradient_and_mean_greedy_target():
    agent, batch, actions = example()
    loss = agent.loss(batch, actions)
    # Target N(3, 0.5^2); select mean=4, not the higher-variance action.
    torch.testing.assert_close(loss, torch.tensor(6.25))
    loss.backward()
    expected = torch.tensor([
        [[-4., 3.], [0., 0.]],
        [[2., -1.5], [0., 0.]],
    ])
    torch.testing.assert_close(agent.model.values.grad, expected)
    assert agent.act(batch.new_observation, actions).item() == 0


def test_terminal_target_is_point_mass_and_has_no_successor_gradient():
    agent, batch, actions = example(terminal=True)
    loss = agent.loss(batch, actions)
    torch.testing.assert_close(loss, torch.tensor(4.))
    loss.backward()
    torch.testing.assert_close(
        agent.model.values.grad, torch.tensor([
            [[0., 4.], [0., 0.]], [[0., 0.], [0., 0.]],
        ]),
    )


def test_deterministic_chain_converges_with_full_gradient_sgd():
    agent, _, actions = example()
    agent.optimizer = torch.optim.SGD(agent.model.parameters(), lr=0.1)
    batch = TransitionBatch(
        torch.tensor([[0.], [0.], [1.], [1.]]),
        torch.tensor([[0.], [1.], [0.], [1.]]),
        torch.tensor([1., 0., 4., 3.]),
        torch.tensor([False, False, True, True]),
        torch.tensor([[1.], [1.], [0.], [0.]]),
    )
    for _ in range(600):
        agent.update(batch, actions)
    expected_means = torch.tensor([[3., 2.], [4., 3.]])
    torch.testing.assert_close(
        agent.model.values[..., 0], expected_means, atol=1e-5, rtol=0,
    )
    torch.testing.assert_close(
        agent.model.values[..., 1].abs(), torch.zeros(2, 2), atol=1e-5, rtol=0,
    )
    assert agent.loss(batch, actions).item() < 1e-10

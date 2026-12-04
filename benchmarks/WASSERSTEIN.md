# Full-gradient Gaussian DQN experiment

Run from the repository root:

```sh
uv run --extra cpu python -m benchmarks.wasserstein_dqn
uv run --extra cpu python -m benchmarks.wasserstein_dqn --optimizer adam
uv run --extra cuda python -m benchmarks.wasserstein_dqn --device cuda
uv run --extra cpu pytest tests/test_wasserstein_dqn.py
```

This branch is based on the remote replay branch, not the unpublished local
Gaussian DQN experiment. The existing scalar DQN and TD3 are unchanged.

The learner uses squared 2-Wasserstein distance between univariate Gaussian
return approximations: (mean - target_mean)^2 + (std - target_std)^2.
Successor selection is mean-greedy over supplied candidates; gradients flow
through the selected successor mean and scale. The terminal target is a point
mass at the reward, and truncations bootstrap. There is no target network,
gradient clipping, variance floor, entropy temperature or target detach.

The network uses abs(raw_scale) so zero variance can be represented exactly.
At exactly zero its subgradient is zero, which can impede recovery from zero
if a positive scale is needed. The fixed-replay benchmark is intentionally
offline, with random data and greedy evaluation. Compare optimizer choices
at independently tuned learning rates; this is not a guarantee of control
performance. For stochastic transitions this per-transition Gaussian W2 loss
does not generally recover the true return law. The local stability argument
only covers realizable zero-residual solutions with a fixed greedy branch;
neural parameterization, incomplete action coverage and finite step sizes
remain limitations. Return variability is not epistemic uncertainty.

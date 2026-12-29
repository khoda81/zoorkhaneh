# AIM on Bellman equations

Use `zoorkhaneh.models.aim` to train by predicting each missing reward from the
other equations in a batch of replay windows. The actor draws all action values
jointly. This model is opt-in. The existing MLP and C₁ policies are unchanged.

## Try it

With the [local control plane](../../rust/control/README.md) running, start the
trainer and set a training target as usual.

```sh
JAX_ENABLE_X64=1 uv run --no-sync zoorkhaneh \
    --capacity 65536 --batch-size 32 --temporal-size 16 --update-chunk 8 \
    --p 0.01 --lr 0.001 --optimizer adam --seed 42 \
    initialization:create-actor --initialization.env CartPole-v1 \
    --initialization.model zoorkhaneh.models.aim
```

In another terminal, run the usual collector.

```sh
uv run --no-sync python -m scripts.collect --envs 4 --episode-latent
```

For a local correctness check without the daemon, run
`JAX_PLATFORMS=cpu uv run --no-sync pytest -q tests/test_aim.py`.

Each update samples disjoint windows, so the same replay node cannot be
selected twice. Allocate at least `batch_size * (temporal_size + 1)` nodes.
All windows share a single solve. A window of length one still uses the other
windows for evidence. Longer windows expose shared successor coordinates.
The loss is mean held-out negative log density in nats per valid equation.
Use fresh rollouts for evaluation. This training metric reuses old experience.

## What the model conditions on

For each replay node and action, the MLP predicts a mean, a row of features
and a positive local variance. In a joint draw, the shared standard normal
vector has 32 coordinates. Each node-action pair also has its own independent
standard normal coordinate. This gives a prior covariance
$K=FF^T+D$ with diagonal $D$. There is no independent noise on the equations.

Freeze a greedy policy using the prior means for the current update. Each
valid row of $H$ picks the recorded action and subtracts $1-p$ times the
frozen successor action. Terminal rows have no successor term. Truncations
and live window tails use the actual successor. Adjacent rows share a local
variable only when the chosen and recorded actions agree. Identical observations
at different replay nodes share the learned function but have distinct local
variables. These are exact constraints for this fixed policy, not an optimality
solve over the posterior samples.

For $P=(HKH^T)^{-1}$ and $a=P(r-Hm)$, the conditional prediction for row $i$
has mean $r_i-a_i/P_{ii}$ and variance $1/P_{ii}$. Its own reward cancels.
See [Rasmussen and Williams, Eq. 5.12](https://gaussianprocess.org/gpml/chapters/RW5.pdf).
Invalid edges contribute zero and cannot connect paths. The implementation uses
two time scans over the tridiagonal blocks of $HDH^T$ and one rank-space
Cholesky factorization per solve. For $n$ edges and rank $d$, the solver uses
$O(nd^2+d^3)$ work and $O(nd+d^2)$ memory. Enable JAX x64 for more precision
in the solve, especially on long chains. Network parameters remain float32.

## Acting and inspection

After each nonempty update the learner conditions the updated prior on that
batch. Actor snapshots carry only the network and the shared latent's posterior
mean and sampling matrix. Changing the discount on actor load resets that
posterior. The next training loss starts from the network prior,
so the actor's conditioning rewards cannot leak into a mask.

For a new observation the actor samples the shared latent once for all actions
and adds a local draw per action. A zero latent gives the posterior mean.
The collector's `--episode-latent` reuses both parts of the draw until reset.
A live observation is a fresh node even if an observation array repeats.
To inspect a draw at the actual replay coordinates, use the batch directly.

```python
from zoorkhaneh.algorithms.aim import sample_context

prediction = policy.predict(batch)  # mean, variance and NLL per edge
q = sample_context(policy.window_prior(batch), batch, policy.p, key)
```

The sampled array has shape `(batch_size, temporal_size + 1, num_actions)`.
It satisfies the retained equations up to arithmetic precision. It is not
stored in the actor. For custom replay samplers, preserve the disjoint-window
contract before using this model.

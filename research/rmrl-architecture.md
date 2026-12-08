# RMRL neural architecture ablation

## Experimental design

All joint runs used full successor differentiation, Adam, $\gamma=.99$, batches of 256, and 64 optimizer updates per scan. The default learning rate was .003. Each comparison used the same immutable replay, evaluation resets, and update budget. The seeded evaluator measured sampled actor, greedy actor, and greedy critic or anchor separately. Direct and anchored critics were both screened for discrete tasks. Continuous features stayed 64-dimensional so that increasing hidden width did not change the dimension summed by the regret term. The continuous anchor still uses its final tanh bound.

| Network | Hidden widths | Initialization and controls |
| --- | --- | --- |
| Tanh MLP | 64, 64 | Original uniform bound $1/\sqrt{n_{\rm in}}$ for every affine layer |
| SiLU MLP | 64, 64 | Hidden uniform bound $\sqrt{6/n_{\rm in}}$ and original output bound |
| SiLU MLP | 256, 256 | Same initialization as the narrow SiLU MLP |
| SiLU ResNet | 256, 256, 256, 256 | One SiLU stem and three one-affine residual branches scaled by $1/\sqrt{3}$ |
| Pre-LayerNorm SiLU ResNet | 256, 256, 256, 256 | Same stem, branches and weights, with LayerNorm before each residual affine |

The equal-width legacy-initialized SiLU MLP isolates the activation from the initializer at identical starting weights. A plain 256-wide four-layer SiLU MLP matches the unnormalized ResNet's parameter count and affine weights. An affine-only ResNet matches the LayerNorm ResNet's count, initialization and branch layout. Its learnable scales and shifts receive the original residual stream, while LayerNorm applies them to unit-variance centered inputs. This design tests normalization with a matched learnable parameter count. [Networks](../zoorkhaneh/networks.py) · [JAX variance scaling](https://docs.jax.dev/en/latest/_autosummary/jax.nn.initializers.variance_scaling.html) · [Layer normalization](https://arxiv.org/abs/1607.06450)

The probes record parameter counts, warmed scan timing, terminal and combined Bellman residuals, regret and entropy, layer preactivation scales, low activation-derivative fractions, gradient norms and proposed Adam increments. The CartPole controls also record the Gram matrix of full Bellman Jacobian rows on 32 common probe transitions. Its largest eigenvalue measures local residual sensitivity on that batch. The reported spectral ratio uses eigenvalues larger than $10^{-6}$ of the largest. It is a resolved local ratio for a residual Jacobian. Adam uses its own diagonal rescaling and momentum, and the spectrum does not predict its stability limit by itself.

## Fixed-critic MountainCar

I restored the exact full-gradient direct critic from the previous 49,152-update grid run. It still reached 16 of 20 goals at mean return −129.1. The archived replay has three actions at every one of 4,096 states. The actor-only experiment samples these states uniformly and minimizes the same exact $\mathbb E_\pi[D^2]$ gap as `single-exact`. All comparisons use 8,192 updates and the same state sampling stream. The reported gap is the exact full-grid mean, including the states needed for successful behavior.

| Cold actor | Trainable parameters | Final exact gap | Greedy right on grid | Sampled goals out of 20 |
| --- | ---: | ---: | ---: | ---: |
| Tanh 64 × 2 | 4,547 | .00160061 | 100.0% | 0 |
| SiLU 64 × 2, legacy init | 4,547 | .00160058 | 100.0% | 0 |
| SiLU 64 × 2 | 4,547 | .00160058 | 100.0% | 0 |
| SiLU 256 × 2 | 67,331 | .00160056 | 100.0% | 0 |
| Plain SiLU 256 × 4 | 198,915 | .00158874 | 97.5% | 0 |
| SiLU ResNet 256 × 4 | 198,915 | .00160051 | 100.0% | 0 |
| Affine-only SiLU ResNet 256 × 4 | 200,451 | .00160055 | 100.0% | 0 |
| Pre-LayerNorm SiLU ResNet 256 × 4 | 200,451 | .00159901 | 99.6% | 0 |

The Tanh MLP had effectively zero low-slope hidden activations in either layer at the end of its cold run. Its mean policy entropy was $1.75\times10^{-6}$ nats, and the last scanned actor gradient norm was $6.4\times10^{-7}$. All other cold runs also approached a policy that pushes right. The LayerNorm control had 8.6% low-slope activations in its final branch, compared with 34.4% for the matched affine-only control. It still chose right on 99.6% of the grid. The collapse survives removing hidden tanh, changing parameter count, adding skips, and using sample-wise normalization.

The old cross-entropy clone had exact loss .00019808, about 8.1 times below the archived right-only policy's .00160061. Starting exact regret optimization from that clone reduced the full-grid loss to .00000631 after 512 updates and .00000295 after 8,192. Its goal counts were 19/20 initially, 20/20 at 512, and 16/20 at the end. Performance converged near the greedy critic's own evaluation. This is a lower-gap, competent solution reached with the original architecture. Cold optimization converges to a different solution. [Frozen actor runs](../artifacts/rmrl-architecture/mountain) · [Loss and goal curves](../artifacts/rmrl-architecture/mountain-frozen-actor.png)

The wide SiLU actor cloned the same critic's greedy labels to 17/20 and exact gap .00009335. Continuing exact regret optimization reduced its gap to .00000391 and ended at 16/20. The warmed tanh policy retained competence even with 82.5% low-slope activations in its second hidden layer. Its failed cold counterpart had effectively zero low-slope activations there. In this experiment, hidden saturation does not track the policy collapse.

For fixed $c_i=D_i^2$, the logit derivative is $\pi_i(c_i-\mathbb E_\pi[c])$. On this grid the mean cost of always going right is roughly one-thousandth the mean cost of always going left. Global updates can quickly suppress left, and the small $\pi_i$ factor then makes the states that require it contribute little gradient. The experiment establishes both an accessible low-gap solution from the clone and a repeatable acquisition failure from the cold starts tested. It leaves the global minima and convergence of the unrestricted joint objective open.

## Joint MountainCar grid

On the same grid, the wide SiLU networks improved critic acquisition. After 32,768 joint updates in seed 0, the direct critic reached 20/20 at −115.6 and the anchored critic reached 20/20 at −112.5. At the same recorded checkpoint, the previous tanh direct and anchored critics reached 12/20 and 15/20. In seed 1 the direct wide critic reached 18/20 at −123.7, versus 5/20 at −179.2 for tanh. All sampled actors in these comparisons scored −200. The seed-0 wide direct actor chose right on all 4,096 states, even though its critic chose left or coast on 1,746. Its full-grid mean probability for left was $9.74\times10^{-33}$ in float32. A network that produced better greedy critic rollouts also produced an actor with almost no remaining gradient signal for exploring alternatives. [Joint grid runs](../artifacts/rmrl-architecture/joint-grid) · [Full-grid predictions](../artifacts/rmrl-architecture/joint-grid-summary.json)

## CartPole acquisition and retention

Seed-0 architecture screen at 16,384 joint updates, with evaluations every 1,024 and ten episodes per policy. The total parameter count includes the actor. The first 500 and post-500 minimum describe observed sampled actor checkpoints.

| Network | Critic | Parameters | First 500 | Post-500 minimum | Final sampled actor | Final greedy critic |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tanh 64 × 2 | Direct | 9,220 | 15,360 | 500.0 | 500.0 | 446.9 |
| Tanh 64 × 2 | Anchored | 13,765 | 6,144 | 468.8 | 493.5 | 500.0 |
| SiLU 64 × 2 | Direct | 9,220 | — | — | 453.2 | 284.5 |
| SiLU 64 × 2 | Anchored | 13,765 | 10,240 | 481.8 | 481.8 | 472.1 |
| SiLU 256 × 2 | Direct | 135,172 | 2,048 | 440.9 | 500.0 | 379.7 |
| SiLU 256 × 2 | Anchored | 202,501 | 6,144 | 452.6 | 500.0 | 461.6 |
| SiLU ResNet 256 × 4 | Direct | 398,340 | 4,096 | 289.1 | 372.7 | 458.6 |
| SiLU ResNet 256 × 4 | Anchored | 597,253 | 10,240 | 472.5 | 500.0 | 403.4 |
| Pre-LayerNorm SiLU ResNet 256 × 4 | Direct | 401,412 | 3,072 | 8.9 | 8.9 | 251.4 |
| Pre-LayerNorm SiLU ResNet 256 × 4 | Anchored | 601,861 | 16,384 | 500.0 | 500.0 | 491.2 |

The wide SiLU direct model acquired the task early in this screen. The anchored comparison reached 500 at the same checkpoint for wide SiLU and tanh. The pre-LayerNorm direct actor acquired a high-return policy, then collapsed to a single-action-like return. The greedy critic still averaged 251.4 at that endpoint. In the equal-parameter-count controls, the plain four-layer SiLU MLP, ResNet and pre-LayerNorm ResNet all reached 500 during separate 8,192-update runs. The plain MLP fell to 8.9 after first reaching it. The affine-only ResNet peaked below 500. These are exploratory seed-0 comparisons. The algebra of the skip and normalization branches changes the update field at fixed parameter count. [Seed-0 screen](../artifacts/rmrl-architecture/cartpole) · [Matched controls](../artifacts/rmrl-architecture/cartpole-controls)

### Step size and conditioning

The first Adam update used the same deterministic sample of 256 replay rows for each architecture below. Each residual-change number is the RMS difference of $e$ before and after that .003 step, using the same batch. The table shows how similar or identical parameter step norms can produce very different function changes.

| Direct network | CartPole critic step norm | CartPole RMS change in residual | Acrobot RMS change in residual |
| --- | ---: | ---: | ---: |
| Tanh 64 × 2 | .204 | .110 | .392 |
| SiLU 64 × 2, legacy init | .204 | .041 | .197 |
| SiLU 64 × 2 | .204 | .136 | .366 |
| SiLU 256 × 2 | .780 | .491 | 4.927 |
| Plain SiLU 256 × 4 | 1.339 | .710 | 8.951 |
| SiLU ResNet 256 × 4 | 1.339 | 1.087 | 15.641 |
| Affine-only SiLU ResNet 256 × 4 | 1.344 | 1.093 | 15.725 |
| Pre-LayerNorm SiLU ResNet 256 × 4 | 1.344 | 3.493 | 2.650 |

The near-equal parameter step norms of the two normalization controls conceal a change from 1.09 to 3.49 in CartPole residuals and from 15.72 to 2.65 in Acrobot. On the CartPole direct critic, initial largest Gram eigenvalues ranged from about 38 for legacy-initialized SiLU64 and 77 for tanh64, to 2,333 for SiLU256 and roughly 7,800–9,100 for the residual controls. Layer normalization reduced the largest eigenvalue relative to the affine-only control on the local probe and still increased the actual Adam residual step. These measurements distinguish the effect of scaling the function from the size of the parameter vector or a single conditioning statistic. [Matched first steps](../artifacts/rmrl-architecture/initial-step.json) · [Gram matrices](../artifacts/rmrl-architecture/cartpole-controls)

In Acrobot's anchored critic, the first-update residual change was .57 with tanh64, .90 with SiLU64 at legacy initialization, and 23.45 with native SiLU64. The initial combined loss increased from 1.48 to 2,052.67 between the two SiLU initializations. Both SiLU runs ultimately failed to reach the goal, as did their equal-width tanh control. The initialization greatly changed the scale of the problem. It did not explain this common endpoint.

The CUDA timing recorded warmed learner scans separately from evaluations and initial compilation. The direct CartPole controls observed approximately 1,364 updates/s for tanh64, 743–803 for SiLU64, 302 for SiLU256, and 211–360 for the four-layer controls. These figures come from concurrent local runs and include contention. [Per-run timing](../artifacts/rmrl-architecture/cartpole-controls)

I lowered the rate to .001 for architectures with larger measured function-space steps and kept the 16,384-update CartPole budget. Each cell below shows the final sampled return and, after a slash, the lowest measured return after the actor first reached 500.

| CartPole configuration | Adam .003 | Adam .001 |
| --- | ---: | ---: |
| Wide SiLU direct, seed 0 | 500.0 / 440.9 | 496.6 / — |
| ResNet direct, seed 0 | 372.7 / 289.1 | 500.0 / 482.9 |
| ResNet direct, seed 1 | 500.0 / 186.9 | 500.0 / 497.7 |
| ResNet direct, seed 2 | 411.5 / 78.7 | 500.0 / 496.4 |
| Pre-LayerNorm direct, seed 0 | 8.9 / 8.9 | 450.9 / 416.6 |
| Pre-LayerNorm anchored, seed 0 | 500.0 / 500.0 | 500.0 / 391.9 |

The direct ResNet's post-acquisition dips were much smaller at .001 in all three test seeds. The direct pre-LayerNorm run also became substantially more stable. For the anchored pre-LayerNorm run .001 reached 500 at 6,144 updates, compared with 16,384 at .003. It then dipped before recovering. The .003 anchored actor first reached 500 at the last checkpoint. The rate control supports an architecture–optimizer interaction for the large regressions. [Rate controls](../artifacts/rmrl-architecture/lr-controls)

### Three-seed replication

The 24,576-update replication compared wide SiLU and baseline tanh, with the same eval interval as the screen. Each triplet is in seed order 0, 1, 2.

| Network and critic | First sampled 500 | Lowest subsequent sampled return | Final sampled return | Final greedy critic return |
| --- | --- | --- | --- | --- |
| Tanh direct | 11,264 / 10,240 / 14,336 | 375.0 / 377.9 / 466.0 | 500 / 500 / 500 | 500 / 500 / 467.9 |
| Wide SiLU direct | 4,096 / 2,048 / 9,216 | 412.5 / 285.6 / 386.8 | 499.6 / 495.7 / 500 | 446.1 / 487.0 / 460.0 |
| Tanh anchored | 6,144 / 5,120 / 4,096 | 459.3 / 434.0 / 427.6 | 500 / 500 / 500 | 500 / 500 / 500 |
| Wide SiLU anchored | 6,144 / 6,144 / 11,264 | 484.8 / 470.7 / 478.6 | 500 / 497.7 / 500 | 500 / 500 / 476.8 |

The direct wide SiLU actor reached 500 earlier than tanh in all three replications. It showed deeper subsequent dips in two seeds. The wide anchored actor acquired more slowly in two seeds and had shallower observed dips in all three. Acquisition and retention favored different combinations of architecture and critic. [Replication histories](../artifacts/rmrl-architecture/cartpole-seeds) · [Return curves](../artifacts/rmrl-architecture/cartpole-replicates.png)

## Transfer beyond CartPole and MountainCar grid

These are seed-0 comparisons at 16,384 updates, with the tanh entries taken at the common checkpoint from the prior identical-replay runs. The compact screen tests SiLU64 and SiLU256 on four tasks and extends SiLU256 to the larger environments. Evaluation uses the same five resets within each comparison. In the last column the evaluated policy is greedy Q for direct or the continuous anchor for continuous tasks. The anchored discrete case uses the minimum-regret action.

| Environment and critic | Tanh 64 × 2 sampled actor | SiLU 64 × 2 sampled actor | SiLU 256 × 2 sampled actor | SiLU 256 × 2 greedy critic or anchor |
| --- | ---: | ---: | ---: | ---: |
| Acrobot, direct | −500.0 | −500.0 | −500.0 | −500.0 |
| Acrobot, anchored | −500.0 | −500.0 | −500.0 | −500.0 |
| LunarLander, direct | −607.8 | −505.0 | −782.1 | −1609.9 |
| LunarLander, anchored | −704.8 | −613.1 | −600.6 | −586.6 |
| Pendulum, anchored | −1876.6 | −1891.3 | −1909.6 | −1815.2 |
| MountainCarContinuous, anchored | −31.6 | −0.5 | −0.5 | −0.3 |
| LunarLanderContinuous, anchored | −737.9 | — | −132.2 | −301.7 |
| BipedalWalker, anchored | −116.3 | — | −109.6 | −181.1 |
| Reacher, anchored | −34.8 | — | −47.7 | −107.6 |
| Hopper, anchored | 3.4 | — | 4.3 | 1.8 |
| HalfCheetah, anchored | −440.0 | — | −242.5 | −442.0 |

Continuous LunarLander's wide actor improved substantially over tanh in both trials. The second seed ended at −544.3 for wide SiLU versus −905.8 for tanh. The seed-0 wide actor's best final evaluation episode was −41.2, well below the previous teacher's mean of 270.9. The wide MountainCarContinuous actor's near-zero return came with zero goal achievements and episodes at the time limit. It learned low effort. Wide BipedalWalker also ran to the time limit, with little reward and no evidence of traversing the course. The HalfCheetah actor improved over the tanh checkpoint and still scored below the local PPO teacher. None of these short screens matched the successful policy-cloning or teacher controls from the previous report. [Narrow and wide screens](../artifacts/rmrl-architecture/screen) · [Wide discrete and classic-control runs](../artifacts/rmrl-architecture/wide-screen) · [Larger environments](../artifacts/rmrl-architecture/large-screen) · [Continuous LunarLander replication](../artifacts/rmrl-architecture/large-replicate)

## Findings and limits

- **Critic learning is architecture- and optimizer-sensitive.** Width sped up direct-Q CartPole acquisition and yielded better grid critics at a matched budget. The LayerNorm control changed residual steps at essentially the same parameter step norm. A lower rate substantially improved retention in the direct residual cases.
- **The cold actor failure survives the architecture sweep.** It also survives exact action expectation and a fixed critic. The same objective supports effective low-gap behavior with both tanh and SiLU from a competent initialization. This implicates the path taken by the regret-weighted optimizer, with saturation in the policy probabilities as a limiting mechanism. The hidden-activation measurements show that feature saturation is unnecessary for that failure.
- **The broader failures persist at the tested budget.** Coverage and the choice of actor update field still matter when a wider critic fits useful values. These experiments establish relative effects on fixed replay and matched schedules. Architecture-specific long-run optimization and stability at ideal ROSE/AROSE equilibria remain open.

## Reproduction

The [JSON run index](../artifacts/rmrl-architecture/runs.json) lists complete experiments, their config and evaluation rows. [Fixture checksums](../artifacts/rmrl-architecture/fixture-sha256.txt) cover replay, the old critic and actor inputs, and the teacher archives. Raw probabilities, residual Gram matrices, final weights, activation statistics, progress logs, and W&B run directories are under [the architecture artifacts](../artifacts/rmrl-architecture). The original tanh checkpoints were restored by specifying `--architecture tanh`. The benchmark validates the recorded activation family when checkpoint metadata is present.

W&B has all 75 architecture runs. The first 73 were recorded offline and uploaded with `wandb sync`. The last two rate controls reported online. I verified the finished run IDs and matched final update counts and all three evaluation means against their local logs. [Forge project](https://forge.coreweave.com/wandb/axiom/zoorkhaneh) · [Verified run manifest](../artifacts/rmrl-architecture/wandb-verified.json)

```bash
WANDB_MODE=online WANDB_ENTITY=axiom uv run --no-sync python -m benchmarks.rmrl_dynamics \
  --env CartPole-v1 --mode single --critic direct --architecture silu --hidden 256 256 \
  --load-replay cartpole.npz --offline-updates 24576 --capacity 131072 \
  --batch-size 256 --update-chunk 64 --eval-every 1024 --eval-episodes 10 \
  --wandb --wandb-project zoorkhaneh --output artifacts/rmrl-architecture/recheck-cart

WANDB_MODE=online WANDB_ENTITY=axiom uv run --no-sync python -m benchmarks.rmrl_frozen_actor \
  --architecture tanh --grid artifacts/rmrl-dynamics/mountain/grid64.npz \
  --critic-trace artifacts/rmrl-dynamics/mountain/grid-direct-full/trace-049152.npz \
  --actor-weights artifacts/rmrl-dynamics/mountain/grid-clone-critic/weights.npz \
  --wandb --output artifacts/rmrl-architecture/recheck-warm-actor
```

The suite passed 76 tests, including the legacy initializer and continuous regret checks across all architecture variants. A production CLI smoke run also trained a pre-LayerNorm continuous model. Ruff passed for the new network and experiment files and the new tests.

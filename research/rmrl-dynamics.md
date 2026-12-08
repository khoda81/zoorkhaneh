# RMRL learning dynamics on fixed replay

The [neural architecture follow-up](rmrl-architecture.md) tests matched initialization, width, residual connections and normalization. It includes the fixed-critic cold and warm actor experiments, three-seed CartPole comparisons, and the broader replay screen.

## Scope and controls

The experiments ran locally from `a8c180b5` using the existing JAX learner and replay ring. RMRL runs used $\gamma=0.99$, learning rate 0.003, batch size 256, two 64-unit hidden layers and 64 optimizer updates per scan. Adam and `single` were the defaults. The optimizer and action-expectation ablations changed one of those defaults at a time. Frozen runs used immutable archives and performed their allotted optimizer updates. Online, the learner's update count depended on collection and execution timing.

The CartPole reproduction ran through the production CLI with ten evaluation episodes per mode and the original evaluation seed schedule. The denser research evaluator used common reset seeds beginning at 100000, a separate batched action PRNG, and evaluations at explicit update counts. The cross-environment screen used five episodes at each checkpoint. Evaluate the critic by its greedy Q action, or by the learned anchor for continuous tasks. The teacher and behavior-cloning scores indicate whether an archive contains repeatable behavior. DQN and PPO are conventional positive controls with their own objectives.

## Implementation audit

- **Direct Q.** Since $-V(s)+D(s,a)=-Q(s,a)$, its residual is $e=r+\gamma m\max_b Q(s',b)-Q(s,a)$ with $m=1-\mathrm{terminated}$. The current-state max cancels in the Bellman term. It remains in the policy gap. Let $J_x$ denote the derivative of the indicated critic output. The full Bellman derivative is $2e[\gamma mJ_{V(s')}-J_{Q(s,a)}]$. The detached variant supplies only the $-2eJ_{Q(s,a)}$ part. The actor has the same gradient in both variants at equal parameters and an equal sampled batch. [Objective](../zoorkhaneh/rmrl.py#L169)
- **Score estimator.** A fixed action draw supplies $D^2\nabla\log\pi$ to the actor and $\nabla D^2$ to the critic. The multiplier evaluates to 1 and has the score derivative. Continuous conditional scores use the fixed sampled coordinates and sum across action dimensions. `single-exact` averages the same gap under all discrete actions and removes action-sampling variance from both blocks of that gap update. `exact` computes the square of the mean regret. The mathematical estimator assumes an exact draw from $\pi$. JAX's default float32 categorical sampler has a biased tail below roughly $10^{-7}$. Retained-actor experiments below also use the exact expectation. [Action draw](../zoorkhaneh/rmrl.py#L61) · [Single-sample loss](../zoorkhaneh/rmrl.py#L164) · [JAX categorical precision](https://docs.jax.dev/en/latest/_autosummary/jax.random.categorical.html)
- **Mask and serialization.** Collection saves the real post-action observation even when the episode ends. Both end flags can stop an episode, while only termination clears the bootstrap mask. All five replay fields round-tripped exactly on `cartpole.npz`, `demo.npz` and `trained.npz`, including all 794 CartPole and four human MountainCar terminal edges. These archives use integer step rewards. The ring stores float32 cumulative rewards, so noninteger rewards can incur rounding. The archive encodes bootstrap eligibility and the successor, and episode boundaries involving time limits may need to be inferred from discontinuities. [Collector](../zoorkhaneh/collector.py#L99) · [Replay packing](../zoorkhaneh/replay_io.py#L53) · [Gymnasium termination semantics](https://farama.org/Gymnasium-Terminated-Truncated-Step-API)
- **Evaluation.** The evaluator uses independent environments and immutable actor snapshots, stops on either end flag, and reports sampled and greedy returns. The production loop can skip a scheduled intermediate checkpoint while an earlier evaluation is in flight. It always evaluates the final weights when evaluation is enabled. The CLI history is therefore a lower bound on observed regression frequency. [Evaluator](../zoorkhaneh/collector.py#L126) · [Scheduling](../zoorkhaneh/train.py#L163) · [Final evaluation](../zoorkhaneh/train.py#L219)

## CartPole reproduction and retention

All 12 runs share the same 100,000-transition archive and use 100,000 optimizer updates. Each cell lists seeds 0, 1, and 2, respectively. The post-500 minimum uses only observed checkpoints after the first observed sampled mean of 500.

| Critic | Successor gradient | Final sampled mean | Lowest sampled mean after first 500 |
| --- | --- | --- | --- |
| Anchored | Full | 500, 500, 500 | 500, 500, 458.7 |
| Anchored | Detached | 500, 500, 500 | 126.9, 261.6, 241.3 |
| Direct | Full | 500, 500, 500 | 500, 500, 500 |
| Direct | Detached | 500, 500, 115.4 | 75.8, 55.2, 115.4 |

The direct-detached instability reproduced for each seed. The original seed-0 final 167.1 was checkpoint-specific. The new seed-0 run recovered to 500. The other seed-0 endpoints from the original four W&B runs reproduced. Anchored-detached also exhibited drops that a final evaluation would miss. In the dense direct-detached trace the sampled actor scored 500 at update 79,872, fell to 77.5 at 81,920, and returned to 500 at 83,968. Its greedy actor scored 500, 78, and 500 at those checkpoints. A separate dense direct-full trace caught a smaller early regression to 426.8 after first reaching 500, and ended at 493.0. [Extracted CLI and original run histories](../artifacts/rmrl-dynamics/cli-history.json) · [Direct full trace](../artifacts/rmrl-dynamics/traces/cart-direct-full/history.jsonl)

### Raw values and gradients near regressions

The probe set contains 512 uniform sampled rows plus up to 128 terminal rows, with duplicates removed. RMS values below use the indicated mask group. Entropy is the mean over the probe, which overrepresents terminal transitions. V is the median over bootstrapping rows. The first-order slope is the dot product of the true full gradient and the actual Adam parameter increment on the next minibatch. Positive slope points uphill on that batch. The derivative probe uses the next draw and leaves the learner's key and state untouched.

| Update | Sampled actor | Greedy critic | Median V | TD RMS, bootstrap | TD RMS, terminal | Actor entropy, nats |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36,864 | 500.0 | 500.0 | 108.9 | 1.23 | 25.81 | 0.0064 |
| 38,912 | 491.6 | 119.9 | 123.8 | 1.78 | 28.68 | 0.0017 |
| 40,960 | 238.6 | 98.3 | 109.1 | 1.45 | 22.69 | 0.0033 |
| 47,104 | 500.0 | 193.3 | 110.1 | 1.26 | 15.56 | 0.0033 |
| 79,872 | 500.0 | 383.9 | 104.9 | 0.78 | 26.99 | 0.0198 |
| 81,920 | 77.5 | 94.0 | 104.2 | 1.00 | 20.42 | 0.0136 |
| 83,968 | 500.0 | 163.1 | 104.6 | 0.64 | 18.49 | 0.0268 |

These $V$ estimates exceed the 100 ceiling implied by rewards of +1 and $\gamma=0.99$. Low entropy and the matching greedy crashes show that the observed regressions reach the policy's decision rule. The critic often regresses earlier and sometimes recovers earlier. The actor can retain a working policy when greedy critic rollouts already fail. At 36,864 the current-state Bellman gradient had norm 36.76 and the omitted successor contribution had norm 59.31. The cosine of the total full and semi-gradients was −0.804. The detached Adam step had positive full-loss slope on 19 of the 50 probed next minibatches. The full-gradient trace had one positive slope among 26 probes. These are batch-local directions, including Adam's momentum and rescaling. [Trace metrics](../artifacts/rmrl-dynamics/cartpole-trace-metrics.json) · [Figure](../artifacts/rmrl-dynamics/cartpole-regressions.png)

### Checkpoint forks

The forks began at the 36,864-update checkpoint, where both actor and critic scored 500. They used 8,192 further updates, the same replay and initial replay key, and the same weights and Adam moments except in the reset arm. The frozen parameter blocks were checked bitwise. Reset-free full-vs-detached forks directly change the successor derivative while retaining the optimizer's history.

| Fork | Final sampled actor | Final greedy critic | Final terminal TD RMS |
| --- | ---: | ---: | ---: |
| Continue detached | 191.2 | 185.1 | 21.22 |
| Restore successor gradient | 500.0 | 500.0 | 1.05 |
| Continue detached with fresh Adam moments | 439.6 | 113.9 | 26.26 |
| Keep actor weights fixed | 500.0 | 273.9 | 20.53 |
| Keep critic weights fixed | 500.0 | 500.0 | 25.81 |

The restored full gradient reduced terminal error even though a terminal sample itself has the same derivative in either configuration. Updates on continuing edges change the same critic parameters. The frozen-critic control shows that the actor remained competent under further actor optimization against this fixed critic. In the unfrozen detached continuation a policy loss appeared after changing critic estimates. The fresh-Adam arm fell to 214.1 after 1,024 updates. The detached continuation and the parent trace diverged numerically by the next common checkpoint, even though their initial states matched and the replay keys stayed identical. The maximum absolute Q difference on the fixed probe was 11.75 after 2,048 updates. The exact numerical source of divergence remains open. [Fork tensors](../artifacts/rmrl-dynamics/forks) · [Fork code](../benchmarks/rmrl_dynamics.py#L234)

### Adam, SGD and exact action expectation

At matching learning rate and budget, Adam with `single-exact` and direct detached reached 500, then dropped to 94.3 at update 94,208, then reached 500 at the end. Exact full finished at 500, with a single subsequent dip to 499.4 after first reaching 500. Plain SGD with direct detached reached 500 at 28,672, dropped to 368.8, and ended at 421.7. Plain SGD with direct full ended at 18.3 sampled and 49.5 greedy. Removing sampled gap actions and removing Adam each leave a regression in the detached field. The different behavior of full SGD shows that the optimizer and parameter scaling matter for acquisition. The matched scalar step size permits different effective step magnitudes. [Ablation histories](../artifacts/rmrl-dynamics/ablations)

## MountainCar

### Terminal information and behavior cloning

The human archive has four successful chains of lengths 190, 186, 157 and 95, plus two other chains. A uniform 256-transition minibatch has a 69.8% chance of seeing a success-adjacent record. The constraint still applies to only four source states. Each of the 857 source observations has exactly one observed action. I constructed a tabular critic with zero maximum sampled residual that lets an actor select an unobserved, tied-best action at all 857 source observations with zero regret. The archive admits an even simpler witness because each observed reward is −1. Set $V=0$, set the observed action's $Q$ to −1, and assign $Q=0$ to unseen actions. Those unseen actions incur zero gap whatever the terminal mask. [Replay audit](../artifacts/rmrl-dynamics/replay-audit.json) · [Tabular construction](../benchmarks/rmrl_replay_facts.py#L14)

The learned online archive has 995,016 rows, zero true terminations, all rewards −1 and 93.3% right actions. With all masks on, $V=Q=-100$ and $D=0$ give a zero-loss solution for any actor. Its observed positions stop at −0.018, far below the goal. The human archive extends to source position 0.4996.

Policy cloning used the same actor architecture and held-out environment resets. The human data support occasional success, with substantial seed variation. Cloning the clean velocity-direction policy yields reliable success within the same architecture.

| BC replay | Sampled goal count out of 20 | Sampled mean return | Greedy goal count out of 20 |
| --- | --- | --- | --- |
| Human, seed 0 | 1 | −199.2 | 0 |
| Human, seed 1 | 10 | −187.65 | 5 |
| Human, seed 2 | 8 | −190.8 | 5 |
| Generated clean, seeds 0 and 1 | 20, 20 | −135.1, −135.1 | 20, 20 |

Leaving one inferred human episode out produced 2–12 sampled successes out of 20 depending on the withheld episode. The generated clean and mixed archives have 18,190 transitions and 128 real successes. With that replay, all four 49,152-update RMRL variants scored −200 at every evaluation. Frozen DQN with a separate hard target also scored −200 on that trajectory collection at 32,768 updates. This distinguishes imitation of a known behavior from recovery of action preferences from the replay transitions. [BC and frozen-run histories](../artifacts/rmrl-dynamics/mountain)

### Value and regret diagnosis

The controlled mask intervention preserves each state, action, reward and successor of the generated replay and turns all 128 success masks on. Direct full again scored −200. Mean probe V moved from −22.9 with true terminations to −66.8 with all transitions bootstrapping, toward the −100 constant solution. These means use fixed probes within each run. The true-mask probe includes extra terminal rows, so the numbers measure a large change in scale with slightly different probe mixtures. Removing terminal information altered the value fit without enabling behavior.

On the human replay the full direct critic ended at a Bellman RMS of 0.036 and RMS all-action regret of 1.22. The actor selected left on all 857 source observations and had mean gap $1.87\times10^{-4}$. The critic also preferred left on 826 observations. Its estimated V exceeded −1 at 189 source observations, above the ceiling imposed by the −1 step cost. Discounted returns witnessed along success chains depend on the recorded continuation policy. They give a second scale for comparing values near the goal and many transitions upstream. The direct full run on `trained.npz` reached probe mean V of −25.0 at 32,768 updates, with no successful evaluations. The −100 constant is an exact witness and a limit to compare against as value scale develops. [Human replay trace](../artifacts/rmrl-dynamics/mountain/demo-direct-full) · [Online replay trace](../artifacts/rmrl-dynamics/mountain/trained-direct-full)

### Fully covered actions separate the actor from the critic

I queried the standard MountainCar transition function on a $64\times64$ position–velocity grid using all three actions at every source. These 12,288 rows contain 82 terminal transitions and include states outside the visitation distribution of normal resets. Evaluation starts from normal resets. DQN reached 19 of 20 goals with mean return −142.55 on this data. It used the same Q-network widths and a 49,152-update budget, with Huber loss, a hard target refresh every 512 updates and Adam at .001. The RMRL runs used the standard .003 and evaluated both the actor and critic.

| Grid run | Sampled actor return / goals out of 20 | Greedy critic return / goals out of 20 |
| --- | ---: | ---: |
| Direct full | −200 / 0 | −129.1 / 16 |
| Direct detached | −200 / 0 | −200 / 0 |
| Anchored full | −200 / 0 | −135.3 / 16 |
| Anchored detached | −200 / 0 | −200 / 0 |

The full direct actor chose right on every fixed probe. The critic chose other actions on 227 of those 590 probes. The full grid confirmed that the critic's greedy action was left at 1,171 states, coast at 448, and right at 2,477. The mean squared regret of always choosing each action over the grid was 1.781 for left, 0.510 for coast, and only 0.00160 for right. On this learned critic, mistakes from always pushing right were relatively cheap in the loss even when they prevented all successful rollouts.

I froze that trained direct critic and ran 8,192 further `single-exact` updates with fresh Adam moments in two forks. The already saturated actor stayed on right. An actor reset to its initial weights also converged to right on every probe and scored −200. Starting from a fresh policy and removing action-sampling variance were insufficient here. As a control, I took the actual transition for the critic's greedy action at every grid state, and trained the same actor architecture for 8,192 updates with cross-entropy against those labels. The sampled clone reached 19 of 20 goals at −121.3. The critic and state distribution were fixed in both tests. The objectives weight disagreements differently. This establishes that this particular actor architecture can represent successful behavior on the very critic whose regret-gap training produces an unsuccessful policy. [Grid and distillation histories](../artifacts/rmrl-dynamics/mountain) · [Exact grid costs and counts](../artifacts/rmrl-dynamics/mountain/grid-critic-labels.json)

## Cross-environment screen

These are seed-0 final sampled mean returns at 24,576 fixed-replay updates. Teacher and BC means use the same five reset seeds. The mixed replay combines clean and exploratory controller trajectories. Hopper and HalfCheetah replay came from local PPO checkpoints after up to 204,800 training transitions. The PPO checkpoints were selected on separate validation seeds, and the reported teacher returns were re-evaluated in the same Gymnasium 1.4 and MuJoCo 4.0.1 runtime as RMRL. The replay itself was generated under MuJoCo 3.4.0. The locomotion teachers are short-budget reference policies, and the BipedalWalker controller and its clone have limited success.

| Environment | Teacher | BC | Anchored full | Anchored detached | Direct full | Direct detached |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Acrobot-v1 | −132.6 | −117.0 | −500 | −500 | −500 | −500 |
| LunarLander-v3 | 259.7 | 258.9 | −636.0 | −414.4 | −556.5 | −744.7 |
| Pendulum-v1 | −283.2 | −701.3 | −1833.3 | −1788.6 | — | — |
| MountainCarContinuous-v0 | 92.0 | 93.0 | −31.6 | −0.5 | — | — |
| LunarLanderContinuous-v3 | 270.9 | 270.6 | −740.8 | −656.3 | — | — |
| BipedalWalker-v3 | 43.0 | −100.2 | −116.3 | −115.4 | — | — |
| Reacher-v5 | −8.3 | — | −34.8 | −14.9 | — | — |
| HalfCheetah-v5 | 313.3 | — | −440.1 | −273.8 | — | — |
| Hopper-v5 | 629.1 | — | 2.5 | 47.4 | — | — |

The strongest transferable comparison is on Acrobot, both LunarLanders and continuous MountainCar, where clones achieved the demonstrated behavior and RMRL failed to acquire it. On the second Acrobot direct-full seed, Bellman fitting kept mean probe V at 1.15 despite nonpositive rewards. The actor assigned about 62% of its average probe probability to the zero-torque action, downweighted one torque direction below 0.001, and reached no goals. For continuous MountainCar the detached critic estimated mean V at 99.0 on its fixed probe, but the actor obtained −0.51 and reached no goals. The value fit alone did not identify an effective policy. The Hopper/HalfCheetah comparison spans failure termination and pure time limits, and both runs fell short of their local PPO controls. These screen results leave longer budgets and additional seeds open for the larger environments. [Screen histories](../artifacts/rmrl-dynamics/screen) · [PPO and same-engine evaluations](../artifacts/rmrl-dynamics/ppo)

### Online acquisition and continuous retention

Online runs from scratch used 50,000 accepted transitions with the same default optimizer and loss, with learner updates set by the asynchronous runtime. On Pendulum, full and detached ended at −1546.8 and −1552.8 sampled, with 6,400 and 8,640 updates. On continuous MountainCar, full and detached both ended at −0.509 with 9,216 and 6,464 updates. Neither run collected a true success. The nearly zero returns are consistent with minimizing control cost and never exiting the valley. The fixed-replay continuous MountainCar cases received successful teacher transitions and still failed from scratch. [Online histories and replay](../artifacts/rmrl-dynamics/online-history.json)

For retention on the continuous MountainCar teacher replay I initialized the actor from the successful BC run and warmed the critic for 8,192 full-gradient updates with the actor held fixed. The resulting actor reached 10 of 10 goals and averaged 93.0. The anchor reached 8 of 10 goals and averaged 29.6. I forked that checkpoint for 8,192 jointly trained full or detached updates, and for an actor-only control with the critic frozen. Both jointly trained versions reached 0 of 10 goals by the first check at 2,048 and ended at −65.9 and −87.8, respectively. The full critic's terminal residual RMS was only 0.11 at the end. Holding the critic fixed also reduced retention, to 6 of 10 goals and 14.9. This gives a second separation between Bellman fit, a critic's control policy, and stability of a previously competent actor under gap optimization. [Retention forks and tensors](../artifacts/rmrl-dynamics/retention)

## Interpretation of the update fields

Consider a continuous shared output shift by $c$, so $Q$ and $V$ move by $c$ while all regrets are fixed. On a bootstrapping transition the full derivative of $e$ along this direction is $-(1-\gamma)$. The detached derivative is $-1$. True terminal samples give $-1$ in both modes. At $\gamma=0.99$ the derivatives along the common value direction differ by a factor of 100 on continuing edges. This makes the common offset weakly conditioned for full-gradient SGD and makes the detached field responsive to a moving value target. Shared Q features couple those updates to the action ordering. The anchored value head is independent of the action features, while residual changes still affect both blocks through their gradients.

Semi-gradient instability can occur even for infinitesimal SGD. In a one-parameter deterministic example let $Q(s)=\theta$, $Q(s')=2\theta$, $r=0$, and $\gamma=.99$. The same loss is $0.98^2\theta^2$. The full derivative is $1.9208\theta$, and the detached update uses $-1.96\theta$. I verified these with the production direct loss and a fixed one-parameter model. At step size .003, the respective gains on $\theta$ are 0.9942376 and 1.00588. This example establishes a difference in parameter stability. It has a single action and makes no claim about policy returns.

An exact, realizable Bellman and gap zero still gives zero first-order gradients for either field, with finite scores, and is fixed under plain SGD or with zero Adam first moment. A high-return policy can coexist with large residuals, as shown by the CartPole forks. Finite softmax logits and continuous fixed-width sampling also restrict exact zero-regret policies when the optimal action is isolated. The measured retention results concern neural critics and policies at approximate, generally nonstationary points. The tabular ROSE/AROSE equilibrium assumptions are different.

## Hypotheses and open questions

- The combination of shared Q features, rapid value feedback from detachment, and a policy tracking near-greedy regret can explain the CartPole regressions. The direction comparison and checkpoint fork support this mechanism. Which layers first carry the destabilizing update, and how much is due to momentum versus diagonal preconditioning, remain open.
- Under incomplete action support, a nonnegative regret can absorb a negative reward while a barely supervised action remains near zero regret. Where the actor becomes nearly deterministic, its gradient on alternative actions can then be tiny. For an exact discrete actor gap with a fixed critic, the derivative with respect to the logit for action $i$ is $\pi_i(D_i^2-\mathbb E_\pi[D^2])$. The MountainCar grid demonstrates saturation even with every action represented. Its squared-regret scale varies strongly with state and action, so the aggregate update can rapidly suppress actions whose advantages are small in the states that need them. The size of this effect in the screened continuous tasks remains open.
- For a stochastic environment or an observation with hidden state, the single-transition squared residual contains a conditional variance term in addition to the squared conditional mean residual. Full differentiation can optimize that term. The present cross-environment screen changes multiple properties at once, so it leaves the size of this effect in Box2D and MuJoCo open.

## Reproduction and verification

The production run uses JAX 0.12.1, Optax 0.2.9, Gymnasium 1.4.0, and a GTX 1660 Ti. The four original W&B histories were read from their local transaction logs. New W&B runs are recorded offline with tqdm terminal logs, JSONL histories, and NPZ tensors where traced. The archive SHA-256 digests are recorded in [the input manifest](../artifacts/rmrl-dynamics/input-sha256.txt).

```bash
uv run --no-sync pytest -q
uv run --no-sync ruff check benchmarks/rmrl*.py
uv run --no-sync python -m benchmarks.rmrl_replay_facts \
  --round-trip cartpole.npz demo.npz trained.npz

WANDB_MODE=offline uv run --no-sync python -m benchmarks.rmrl_dynamics \
  --env CartPole-v1 --architecture tanh --mode single --critic direct --detach-value \
  --load-replay cartpole.npz --offline-updates 100000 --capacity 131072 \
  --batch-size 256 --update-chunk 64 --eval-every 2048 --eval-episodes 10 \
  --trace --wandb --output artifacts/rmrl-dynamics/recheck-cart-detached
```

The [local panel commands](../artifacts/rmrl-dynamics/run-panel.sh) reproduce the fixed-replay and online comparisons after the replay fixtures are present. [Controller and baseline CLI](../benchmarks/rmrl_controls.py) · [PPO teacher generator](../benchmarks/rmrl_ppo_teacher.py)

The existing suite completed with 70 passing tests. Ruff and formatting checks passed for the added Python benchmarks. The original replay files retained their checksums. The changes comprise separate local jj changes for diagnostics, checkpoint forks, baseline collection and replay auditing, plus this report.

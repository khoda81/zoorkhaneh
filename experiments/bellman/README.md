# CartPole with a Bellman-consistent table

Run from the root of this jj workspace. The standard [local control plane](../../rust/control/README.md) and native I/O extension must be available. The trainer follows the database's existing update target. A target of zero pauses learning.

```bash
export PYTHONPATH="$PWD"
uv run --offline --extra cuda --extra lunar zoorkhaneh \
    --capacity 1000000 --batch-size 512 --gamma 0.99 \
    --lr 1e-3 --optimizer adam --device gpu --seed 42 \
    initialization:create-actor --initialization.env CartPole-v1 \
    --initialization.model experiments.bellman.table
```

In a second terminal at the same root, start the collector.

```bash
export PYTHONPATH="$PWD"
uv run --offline --extra cuda --extra lunar python -m scripts.collect \
    --envs 64 --refresh-seconds 1.0 --seed 52
```

Use <kbd>Ctrl</kbd>+<kbd>C</kbd> in each terminal to stop. Change only the model argument between runs.

| Module | Latent width | Readout |
| --- | ---: | --- |
| `zoorkhaneh.models.mlp` | 1 | Original 64×64 MLP |
| `experiments.bellman.mlp_zero` | 0 | Same architecture with the latent input removed |
| `experiments.bellman.table` | 0 | One shared rank-16 solve |
| `experiments.bellman.table_latent` | 1 | One rank-16 solve per sampled latent |

For trusted actor snapshots, the following command evaluates the collector's sampling rule with 100 resets (800000–800099) and PRNG seed 234. It checks all table anchors at latent values −1, 0 and 1 for the conditional model.

```bash
PYTHONPATH="$PWD" JAX_PLATFORMS=cpu uv run --offline --no-sync python -m experiments.bellman.evaluate actor.npz
```

## Model and scope

The learner, optimizer, loss, sampling rule and online replay are Zoorkhaneh's. The table uses an additional fixed set of eight seeded, complete random CartPole trajectories (199 recorded pairs). The trainer and collector regenerate the same states at model construction with the locked Gymnasium version. This keeps trainable row identities stable across asynchronous snapshots. New collector samples train the model through the ordinary replay loss. They do not replace the 199 anchors. A new anchor set would require new table parameters and matching snapshot metadata.

For recorded action $a_i$, key channel $j$ has logits $p_{i,a_i} w_j$ normalized over rows. The query MLP takes $(s,z)$ and produces two distributions over channels. A single latent draw is shared by the entire anchor solve and both sides of each temporal window. For a fixed policy the recorded values satisfy $y=c+Hu$, where $u$ is the pooled correction, distinct from the sampled latent $z$. The solver computes

$$
(I-\beta^\top H)u=\beta^\top(c-p_{\rm recorded}).
$$

The first exit from each recorded path is found by a reverse cumulative minimum. The unit-reward geometric sum and terminal mask give its exact affine coefficients. Policy improvement ignores differences within eight float32 epsilons times the local value scale to prevent near-tie cycles. Failure to stabilize within 64 evaluations yields nonfinite values. Gradients flow through the final solve. At a stored state, both action values come from the corrected table. Other states use $\alpha(s,z)\beta^\top y$.

This experiment assumes binary actions, unit rewards and true terminal ends. The example uses $\gamma=0.99$. Both the table solve and the residual use the policy discount. It uses the two 64-wide SiLU layers from the MLP for queries. The table's extra head and parameters mean the MLP and table have different parameter counts.

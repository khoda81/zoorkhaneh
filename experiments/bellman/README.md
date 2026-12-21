# C₁ Bellman policy

[`BellmanPolicy`](../../python/zoorkhaneh/algorithms/bellman.py) owns the query encoder, the decoder’s trainable keys and base action values, a separate `FlatReplay` of constraints, and $p$. The [Box model](c1.py) defaults to a learned 16-dimensional embedding, no latent, and 256 replay slots. The solve width is the embedding width plus the latent width.

## Explicit insertion

Keep one [`ReplayWriter`](../../python/zoorkhaneh/engine/replay_runtime.py) per policy replay. It tracks stream heads on the host. Apply each planned patch once, in order, with a fresh key. The trainer has its own replay and writer. No feed is connected automatically. An empty policy returns zeros.

```python
import gymnasium as gym
import jax
import numpy as np
import optax

from experiments.bellman.c1 import make_policy
from zoorkhaneh.engine import learner
from zoorkhaneh.engine.replay_runtime import ReplayWriter
from zoorkhaneh.experience import Message, Transition

key, init_key = jax.random.split(jax.random.key(42))
policy = make_policy(init_key, gym.spaces.Box(-1, 1, (2,)), 3, p=1e-2)
writer = ReplayWriter(policy.replay, seed=7)
opt = learner.init_optimizer(optax.adam(1e-3), policy)

events = [
    (1, Message(np.array([0, 0], np.float32))),
    (2, Message(np.array([0, 1], np.float32))),
    (1, Message(np.array([1, 0], np.float32), Transition(0, 1., False))),
    (2, Message(np.array([1, 1], np.float32), Transition(2, -1., True))),
    (2, None),
]
key, sub = jax.random.split(key)
policy, opt = policy.insert(writer.plan(events), sub, opt)
```

A message carries an observation and the edge from its stream’s preceding observation. Start or unlink a stream with `Message(obs)`. Close it with `(stream_id, None)`. Leave at least one slot free beyond the live heads. The writer relocates heads on collision and removes stale edges. Insertion resamples keys and base values for each written node, clears their Adam moments and preserves the global step. To freeze the constraints, stop inserting.

Actor snapshots and checkpoints carry the policy replay. Only the encoder and decoder participate in gradient updates. Open streams end on restart. Create a fresh writer for the restored replay and begin each stream with a new observation.

## Scalar correction

Let $b_i$ be the base action vector, $a_i$ the recorded action and $y_i$ its Bellman backup. Query rows $\alpha$ use softmax across features. Key columns $\beta$ use softmax across recorded sources. For a fixed latent,

$$
u = \beta^\top (y - b_{\mathrm{recorded}}), \qquad
Q_{i,a} =
\begin{cases}
y_i & a = a_i, \\
b_{i,a} + \alpha_i u & \text{otherwise}.
\end{cases}
$$

The shift preserves gaps between unrecorded actions. Live endpoints receive the shift on every action. A terminal backup is the immediate reward. Following consecutive greedy recorded actions gives $y=c+Hu$, so each policy evaluation solves the $D \times D$ system $(I-\beta^\top H)u=\beta^\top(c-b_{\mathrm{recorded}})$. Gradients pass through the final solve. Failure to stabilize in 64 evaluations yields nonfinite values. At $p=0$, a nonempty replay without terminal anchors has a singular system.

An exact observation match uses the first matching active ring slot. Duplicate observations still have separate constraints. An unseen observation gets the entire action vector $\alpha(s,z)(\beta^\top Q)$ from one query.

Run the CPU correctness checks from the workspace root with `JAX_PLATFORMS=cpu uv run --no-sync pytest -q tests/test_bellman_policy.py`. The [CartPole evaluator](evaluate.py) reports the maximum absolute residual on a trusted snapshot’s recorded constraints, or `null` for an empty replay.

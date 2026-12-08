# Projected policy and replay transfer experiments

This branch retains softmax as the default. Two discrete-only alternatives are
available: `--policy simplex` (projected expected squared-regret descent) and
`--policy simplex-transfer` (also transfers mass from worse policy actions to
better replay actions). Both require `--mode single-exact`, squared regret,
and full successor gradients. Continuous policies are deliberately unchanged.

## Exact field versus neural implementation

For a fixed state, let p be a probability vector, d its nonnegative regret
vector, and rho the conditional replay action law. The exact tabular velocity is

    R_i = sum_b rho_i p_b [d_b-d_i]_+^2
          - sum_a rho_a p_i [d_i-d_a]_+^2
    v = Proj_{T_p Delta}(-d^2 + R).

Set R=0 for the projection-only control. The critic update remains the full
gradient of the squared Bellman residual plus expected squared regret, with p
held fixed in the critic derivative. This does not differentiate R through the
critic: R is an extra actor vector field, not an extra scalar penalty.

The neural actor emits raw scores x, projects them onto the simplex in its
forward pass, and receives -v as a raw-score cotangent via a zero-valued linear
surrogate. The actor gradient bypasses the projection Jacobian and softmax.
This is a neural approximation: shared weights, unconstrained raw scores,
Adam and finite steps need not realize the tabular velocity. Do not claim
neural AROSE. The displayed loss is the original loss, not a potential for the
surrogate field. Zero probability is representable, and its raw-score gradient
can be nonzero. A large raw-score margin can still delay actual mass recovery.

The fixed-critic grid benchmark uses the exact uniform conditional action law
at each state. In joint training it uses the empirical conditional action law
within each minibatch (grouping exactly equal observations). Projection and
expectation need not commute, so this is not an unbiased estimator of the
population projected field. Exact-state grouping is quadratic in batch size;
this is a research path, not a throughput optimization.

## First tests

Run `uv run --no-sync pytest -q tests/test_simplex.py`.

Frozen MountainCar critic comparison (use the existing grid and trace):
 
    WANDB_MODE=online uv run --no-sync python -m benchmarks.rmrl_frozen_actor \
        --architecture silu --hidden 64 64 --policy simplex-transfer \
        --grid artifacts/rmrl-dynamics/mountain/grid64.npz \
        --critic-trace artifacts/rmrl-dynamics/mountain/grid-direct-full/trace-049152.npz \
        --output artifacts/rmrl-simplex/frozen-transfer-s0 --wandb

Repeat for simplex and softmax, and seeds 0,1,2, without reusing output paths.
The fixed benchmark's cross-entropy diagnostic is clipped for simplex policies
with zero mass, and separately named. Its generic regret-gradient probes use
the true forward-map derivative; the train gradient is the prescribed field.

Joint frozen CartPole:

    WANDB_MODE=online uv run --no-sync zoorkhaneh --env CartPole-v1 \
        --critic direct --policy simplex-transfer --mode single-exact \
        --load-replay cartpole.npz --offline-updates 100000 --capacity 131072 \
        --batch-size 256 --update-chunk 64 --wandb --wandb-name simplex-transfer-cart

Use projection-only and softmax controls. SGD is useful for testing the
geometry directly; Adam remains available. The branch does not alter the
continuous distribution family or the original softmax loss modes.

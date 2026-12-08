# Continuous simplex screen

This extension implements the projection-only actor field for the existing
autoregressive piecewise-uniform actor. For each coordinate i, sample a prefix
from the current policy and estimate the conditional squared regret of every
bin by forcing that bin, sampling within it uniformly, and rolling out the
remaining coordinates conditioned on the resulting prefix. These conditional
costs C_i approximate E[D(s,a)^2 | s,a_<i,bin_i]. The actor's raw-score
cotangent is minus Proj_{T_p Delta}(-C_i), with p the projected conditional
probability vector. Zero-mass bins receive counterfactual evaluations.

The critic still receives the original full single-sample gradient of e^2 +
D_b^2. The conditional actor surrogate is zero-valued and supplies no critic
gradient. Softmax and both discrete projected variants are unchanged. Use
`--critic anchored --mode single --policy simplex` for continuous actions.
Transfer is deliberately not implemented for continuous autoregressive policies.

## Scope

This is an experimental neural approximation, not a continuous AROSE theorem.
Only sampled prefixes are updated; conditional cost estimates are noisy and
projection is nonlinear. The uniform bins still cannot concentrate around an
arbitrary isolated optimum as closely as desired with fixed bin widths.
There are O(action_dim * bins) candidate actions per replay state, with
quadratic-in-action-dimension conditional suffix computation. Large action
spaces may be slower or memory-intensive. The existing discrete projection-only
control avoids the conditional computation.

No new hyperparameters: one rollout per bin is the minimal conditional
enumeration design. Keep the existing bin count and all other defaults for
the screen. Future ablations can test conditional cost averaging and
distribution expressivity separately.

"""Use the same Gaussian draw for anchor queries and both sides of each residual."""

from functools import partial

from experiments.bellman.table import make_policy as table_policy

make_policy = partial(table_policy, latent_dim=1)

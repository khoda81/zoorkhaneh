"""CartPole control with the same MLP and a zero-width latent input."""

from functools import partial

from zoorkhaneh.models import mlp

make_policy = partial(mlp.make_policy, latent_dim=0)

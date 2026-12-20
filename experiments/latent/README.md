# Sequential MLP latent pilot

This is a single-seed screening experiment. Use the existing [native trainer and local control plane](../../rust/control/README.md) with a positive update target. Leave the local trainer ports 8080 and 8081 free. The pilot launches its own trainer and collector. It keeps the database target unchanged.

From the Zoorkhaneh root with the native extension built, run

```bash
export PYTHONPATH="$PWD"
uv run --offline --extra cuda --extra lunar python -m experiments.latent.pilot \
    mountain acro sea --root artifacts/latent-pilot
```

Choose a fresh output directory. To run just the episode condition, use `sea --modes episode`. To inspect trusted snapshots after training, run

```bash
PYTHONPATH="$PWD" uv run --offline --no-sync python -m experiments.latent.inspect_actor artifacts/latent-pilot/*
```

- The zero-width MLP and original MLP share the same 64×64 architecture and learner settings. A changed input width also changes the initialization. The runs use seed 42 for training and 52 for the 64 collector streams, with refresh every second. Adam uses 0.001, discount 0.99, batch size 512 and capacity one million.
- The collector draws a fresh scalar Gaussian each step by default. With `--episode-latent` each stream holds its own draw until termination or truncation, including across actor refreshes. The learner still draws one latent per replay window.
- Each run uses a 45-second measurement window starting at the first positive policy version. Every five seconds, the pilot scores a snapshot on 12 fixed Gymnasium starts or 128 DeepSea episodes. It stops after two consecutive means of at least −110 for MountainCar or −100 for Acrobot, or at least 90% success for DeepSea. These are pilot rules. The recorded number of collector steps is approximate because it comes from the latest progress line.
- The DeepSea probe follows [deterministic bsuite DeepSea](https://github.com/google-deepmind/bsuite/blob/main/bsuite/environments/deep_sea.py) with a 10×10 one-hot grid and fixed per-cell action mapping (seed 42). Each right move costs 0.001. Ten right moves yield 0.99. Only the live collector logs goal hits. The integer in each goal log is the episode number in that stream. All streams are synchronized to ten-step episodes.
- For the two control tasks, diagnostics use 64 new starts. Disagreement measures how often two independent draws pick different actions on the same visited state. For DeepSea the diagnostic uses 16,384 latent draws. Per-step success is estimated by multiplying the ten marginal right-action probabilities. Episode success is the fraction of draws that work on all ten diagonal states. These are estimates for frozen policies.

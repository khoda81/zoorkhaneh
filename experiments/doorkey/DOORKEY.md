# Standalone DoorKey experiment

Extract these files into the repository root. Run all commands from there.
No Zoorkhaneh library changes are required after the discrete/custom-model patch.
`PYTHONPATH` exposes the custom environment registration module to all processes.

## Train

```sh
env PYTHONPATH="$PWD" uv run --with minigrid --extra cuda zoorkhaneh \
  --update-chunk 16 --capacity 65536 --batch-size 512 \
  --gamma 1.0 --lr 3e-4 --optimizer adam --device gpu \
  initialization:create-actor \
  --initialization.env experiments.doorkey_env:Zoorkhaneh-DoorKey-8x8-v0 \
  --initialization.model ./experiments/doorkey_model.py
```

For a baseline, substitute `zoorkhaneh.models.mlp` for the model path.
Keep the environment identical across comparisons. The full-grid adapter drops
only the fixed mission, adds key possession and elapsed time, and treats the
intrinsic time limit as terminal (no bootstrap); rewards are unchanged.
This is a fully observed variant, not the default partially observed benchmark.

## Play and record

```sh
env PYTHONPATH="$PWD" uv run --with minigrid --extra human --extra cuda \
  python -m scripts.play --latent-mode step \
  --keys '{"a":0,"d":1,"w":2,"q":3,"s":4,"e":5,"x":6}'
```

A/D = turn left/right, W = forward, Q = pick up, S = drop, E = toggle door,
X = done. F1 records all steps, F2 records overrides, F4 toggles turbo.
The player loads the environment and model identity from the actor automatically.
Set the trainer's update target in the dashboard as usual.

## Optional headless collector

```sh
env PYTHONPATH="$PWD" uv run --with minigrid python -m scripts.collect --envs 8
```

Don't edit the model file while loading snapshots which reference it; its source
hash is checked on load. Use another filename for a new architecture.

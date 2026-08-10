# Zoorkhaneh / general-q

An experimental Python toolkit for reinforcement-learning agents and training loops.

The repository is named **Zoorkhaneh**; the Python package is still published/imported as `general_q`. The code includes agent abstractions, DQN, Gymnasium integration, evaluation/training helpers, serialization utilities, and experiment logging support.

> **Status:** alpha / research code. This is a personal experimentation library rather than a stable general-purpose RL framework.

## Example

The included [`example.py`](./example.py) shows a complete Gymnasium training setup:

```python
import gymnasium

from general_q.agents import DQN
from general_q.utils import evaluate

env = gymnasium.make("LunarLander-v2")
agent = DQN(
    action_space=env.action_space,
    observation_space=env.observation_space,
)

evaluate(env, agent, steps=100_000, train=True)
```

See the full example for custom Q-networks, checkpointing, learning-rate scheduling, and Weights & Biases logging.

## Development

The project is configured as a Poetry package for Python 3.9+.

```bash
poetry install
poetry run pytest
```

## License

MIT — see [`LICENSE`](./LICENSE).

# rl-foundations

🇺🇸 English | 🇧🇷 [Português](README.md)

> Foundational Reinforcement Learning algorithms implemented from scratch — tabular methods and DQN — under a shared `Agent`/`Trainer` architecture.

## Overview
A didactic, experimental, and reusable RL library. Every algorithm implements the same
`Agent` interface (`act`/`learn`/`on_episode_end`), driven by a generic `Trainer` that works
with any Gymnasium-compatible environment. Tabular methods use only NumPy; DQN uses PyTorch.

## Algorithms
| Algorithm | Family | File | Doc |
|-----------|--------|------|-----|
| Q-Learning | TD, off-policy | `rl_foundations/agents/q_learning.py` | [docs](docs/q-learning.md) |
| SARSA | TD, on-policy | `rl_foundations/agents/sarsa.py` | [docs](docs/sarsa.md) |
| Monte Carlo | full return | `rl_foundations/agents/monte_carlo.py` | [docs](docs/monte-carlo.md) |
| DQN | value, deep | `rl_foundations/agents/dqn.py` | [docs](docs/dqn.md) |

## Architecture
- **`Agent`** (`core/agent.py`) — common interface: `act(state, greedy)`, `learn(transition)`, `on_episode_end()`.
- **`Trainer`** (`core/trainer.py`) — generic train/evaluate loop, algorithm-agnostic.
- **`Transition`/`History`** (`core/types.py`) — the shared language between Trainer and Agent.
- **`GridWorld`** (`envs/gridworld.py`) — authored Gymnasium-compatible environment.

Monte Carlo learns from the full episode via `on_episode_end()` — without the `Trainer`
needing to know it differs. That abstraction keeps everything decoupled.

## Installation (uv)
```bash
uv sync --extra deep --extra dev   # deep = PyTorch (DQN); dev = pytest
```

## Usage
```python
from rl_foundations.agents.q_learning import QLearning
from rl_foundations.core.trainer import Trainer
from rl_foundations.envs.gridworld import GridWorld

env = GridWorld(n=5)
agent = QLearning(n_states=25, n_actions=4)
history = Trainer(agent, env, seed=0).train(num_episodes=500)
print(Trainer(agent, env, seed=0).evaluate(num_episodes=10))
```

## Experiments
```bash
uv run python experiments/run_tabular.py   # compares Q-Learning, SARSA, Monte Carlo
uv run python experiments/run_dqn.py       # DQN on CartPole-v1
```
Plots saved to [`results/`](results/).

- **Tabular:** on CliffWalking, Q-Learning (off-policy) learns the risky-optimal path while
  SARSA (on-policy) learns the safe path — the classic contrast between the two families.
- **DQN:** reaches the maximum return (500/500) on CartPole-v1.

## Tests
```bash
uv run pytest
```

## License
MIT — see [LICENSE](LICENSE).

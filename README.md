# rl-foundations

🇧🇷 Português | 🇺🇸 [English](README.en.md)

> Algoritmos fundamentais de Aprendizado por Reforço implementados do zero — métodos tabulares e DQN — sob uma arquitetura comum `Agent`/`Trainer`.

## Visão geral
Biblioteca didática, experimental e reutilizável de RL. Cada algoritmo implementa a mesma
interface `Agent` (`act`/`learn`/`on_episode_end`), conduzida por um `Trainer` genérico que
funciona com qualquer ambiente compatível com Gymnasium. Os métodos tabulares usam apenas
NumPy; o DQN usa PyTorch.

## Algoritmos
| Algoritmo | Família | Arquivo | Doc |
|-----------|---------|---------|-----|
| Q-Learning | TD, off-policy | `rl_foundations/agents/q_learning.py` | [docs](docs/q-learning.md) |
| SARSA | TD, on-policy | `rl_foundations/agents/sarsa.py` | [docs](docs/sarsa.md) |
| Monte Carlo | retorno completo | `rl_foundations/agents/monte_carlo.py` | [docs](docs/monte-carlo.md) |
| DQN | valor, profundo | `rl_foundations/agents/dqn.py` | [docs](docs/dqn.md) |

## Arquitetura
- **`Agent`** (`core/agent.py`) — interface comum: `act(state, greedy)`, `learn(transition)`, `on_episode_end()`.
- **`Trainer`** (`core/trainer.py`) — loop genérico de treino/avaliação, agnóstico ao algoritmo.
- **`Transition`/`History`** (`core/types.py`) — a "linguagem comum" entre Trainer e Agente.
- **`GridWorld`** (`envs/gridworld.py`) — ambiente autoral compatível com Gymnasium.

Monte Carlo aprende do episódio completo via `on_episode_end()` — sem o `Trainer` precisar
saber que ele é diferente. É a abstração que mantém tudo desacoplado.

## Instalação (uv)
```bash
uv sync --extra deep --extra dev   # deep = PyTorch (DQN); dev = pytest
```

## Como usar
```python
from rl_foundations.agents.q_learning import QLearning
from rl_foundations.core.trainer import Trainer
from rl_foundations.envs.gridworld import GridWorld

env = GridWorld(n=5)
agent = QLearning(n_states=25, n_actions=4)
history = Trainer(agent, env, seed=0).train(num_episodes=500)
print(Trainer(agent, env, seed=0).evaluate(num_episodes=10))
```

## Experimentos
```bash
uv run python experiments/run_tabular.py   # compara Q-Learning, SARSA, Monte Carlo
uv run python experiments/run_dqn.py       # DQN no CartPole-v1
```
Gráficos salvos em [`results/`](results/).

- **Tabulares:** no CliffWalking, o Q-Learning (off-policy) aprende o caminho ótimo arriscado,
  enquanto o SARSA (on-policy) aprende o caminho seguro — o contraste clássico entre as famílias.
- **DQN:** atinge o retorno máximo (500/500) no CartPole-v1.

## Testes
```bash
uv run pytest
```

## Licença
MIT — ver [LICENSE](LICENSE).

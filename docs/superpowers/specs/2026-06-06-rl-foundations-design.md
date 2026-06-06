# rl-foundations — Design

> Data: 2026-06-06
> Autor: Lucas Vinicius Oliveira Cardoso (cHIsIMun)
> Status: Aprovado (brainstorming)

## Objetivo

Uma coleção de implementações de algoritmos fundamentais de Aprendizado por Reforço,
projetada para ser **didática, experimental e reutilizável** ao mesmo tempo. Peça de
portfólio voltada a ingresso em mestrado (área de IA/ML), demonstrando fundamentos
sólidos de RL e boa engenharia de software.

Complementa os repositórios existentes do autor:
- `ia` — A2C *aplicado* (usa Stable-Baselines3) a um jogo. Aqui é o oposto: **from scratch**.
- `deep-learning-lib-with-python` — mesma filosofia "implementar do zero para entender".

## Escopo

### Entra
- **Agentes:** Q-Learning, SARSA, Monte Carlo (controle), DQN.
- **Ambientes:** Gymnasium — **CliffWalking-v0** (tabulares) e **CartPole-v1** (DQN) — + um **gridworld autoral**. (FrozenLake como opção secundária documentada.)
- Biblioteca Python instalável + experimentos reproduzíveis + docs por algoritmo + testes.
- READMEs bilíngues (PT principal `README.md` + EN `README.en.md`).
- Licença: **MIT**.

### Fica de fora (YAGNI / próximos repositórios)
- PPO, Actor-Critic, A3C → repositório `ppo-from-scratch` (conversa com `ia`).
- Ambientes complexos (Atari, MuJoCo).
- Framework de config/CLI/registry (over-engineering para fundamentos).
- Tuning automatizado de hiperparâmetros, logging tipo W&B.

## Arquitetura

Três abstrações limpas que se comunicam por interfaces bem definidas (abordagem
"Interface `Agent` + `Trainer` compartilhado").

### Estrutura de pastas

```
rl-foundations/
├── rl_foundations/              # a biblioteca (instalável)
│   ├── core/
│   │   ├── agent.py             # interface Agent (ABC)
│   │   ├── trainer.py           # loop de treino genérico + coleta de métricas
│   │   └── types.py             # Transition, History
│   ├── agents/
│   │   ├── q_learning.py
│   │   ├── sarsa.py
│   │   ├── monte_carlo.py
│   │   └── dqn.py               # único que usa PyTorch
│   ├── envs/
│   │   └── gridworld.py         # ambiente autoral (interface Gymnasium)
│   └── utils/
│       ├── plotting.py          # curvas de aprendizado
│       └── seeding.py           # reprodutibilidade
├── experiments/                 # scripts que rodam e geram gráficos
│   ├── run_tabular.py
│   └── run_dqn.py
├── tests/                       # testes unitários (pytest)
├── docs/                        # READMEs ricos por algoritmo (teoria + resultados)
├── results/                     # gráficos gerados (PNG, versionados)
├── pyproject.toml
├── README.md / README.en.md
└── LICENSE
```

### Dependências
- Tabulares: apenas **NumPy**.
- DQN: **PyTorch** (extra opcional: `pip install rl-foundations[deep]`).
- Ambientes: **Gymnasium**.
- Gráficos: **Matplotlib**.
- Testes: **pytest**.

## Contratos das interfaces

### `Transition`
Estrutura simples (dataclass/NamedTuple): `(state, action, reward, next_state, done)`.
É a "linguagem comum" entre `Trainer` e `Agent`.

### `Agent` (ABC)
```python
class Agent(ABC):
    def act(self, state, *, greedy=False) -> action:
        # escolhe ação; greedy=True desliga exploração (avaliação)
    def learn(self, transition: Transition) -> None:
        # atualiza a partir de (s, a, r, s', done)
    def on_episode_end(self) -> None:
        # hook opcional; default no-op. Monte Carlo aprende aqui.
```

### `Trainer`
```python
Trainer(agent, env, seed=...).train(num_episodes) -> History
Trainer(...).evaluate(num_episodes) -> métricas (greedy=True)
```
Loop por passo: `action = agent.act(state)` → `env.step(action)` → monta `Transition`
→ `agent.learn(transition)`. No fim do episódio: `agent.on_episode_end()`.
Retorna `History` (retornos por episódio, comprimentos).

**Decisão-chave (sem vazamento de abstração):** `learn(transition)` por-passo cobre
Q-Learning/SARSA/DQN. Monte Carlo acumula transições internamente e aprende em
`on_episode_end()`. O `Trainer` não sabe que MC é diferente.

## Experimentos, reprodutibilidade e didática

### Experimentos (`experiments/`, scripts .py — não notebooks)
- `run_tabular.py` — treina Q-Learning, SARSA e Monte Carlo em **CliffWalking-v0**
  (ambiente clássico onde a diferença on-policy vs off-policy fica visível) e também no
  **gridworld autoral**, com seed fixa, gerando gráfico comparativo de curvas de
  aprendizado (retorno por episódio + média móvel).
- `run_dqn.py` — treina DQN em **CartPole-v1**; gera curva de aprendizado.

> Ambientes definidos: tabulares em CliffWalking-v0 + gridworld autoral; DQN em CartPole-v1.
> FrozenLake fica como opção secundária documentada, não como experimento principal.
- Cada script salva PNG em `results/` e imprime métricas finais (avaliação greedy).

### Reprodutibilidade
- `utils/seeding.py` — semeia Python/NumPy/PyTorch/env de uma vez.
- Seeds fixas; resultados versionados em `results/`.
- Gráfico comparativo tabular com média ± desvio sobre N seeds.

### Didática (`docs/` + READMEs)
- `docs/<algoritmo>.md` por algoritmo: intuição, equação de atualização, diferenças-chave
  (ex.: SARSA on-policy vs Q-Learning off-policy), gráfico de resultado embutido.
- `README.md` principal: tabela dos algoritmos, o que cada um demonstra, como rodar,
  curva comparativa como "hero image".

## Testes (`tests/`)
Testes de sanidade que também são didáticos:
- Q-Learning converge para política ótima num gridworld determinístico pequeno
  (asserção sobre retorno após treino).
- Interface `Agent` respeitada por todos os agentes.
- `Trainer` roda um episódio sem erro.
- Reprodutibilidade: mesma seed → mesmo resultado.

## Gridworld autoral (`envs/gridworld.py`)
- Grid NxN: estado inicial, objetivo (recompensa +), buracos/penalidades (recompensa −),
  movimento determinístico (estocasticidade leve opcional).
- Implementa interface Gymnasium (`reset`, `step`, `action_space`, `observation_space`).
- Propósito: (1) demonstrar entendimento da mecânica do env por dentro; (2) ambiente
  controlado onde a política ótima é verificável manualmente (útil nos testes).

## Critério de sucesso
Quem abre o repositório: entende cada algoritmo (docs), confia que funciona
(testes + curvas reproduzíveis) e consegue reusar a interface `Agent`/`Trainer` no
próximo projeto (`ppo-from-scratch`). Para o autor: peça de portfólio que evidencia
fundamentos sólidos de RL aliados a boa engenharia de software.

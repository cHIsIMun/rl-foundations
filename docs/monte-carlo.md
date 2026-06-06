# Monte Carlo (controle)

**Família:** métodos de Monte Carlo (aprende do retorno completo do episódio).

## Ideia
Não faz *bootstrap*: espera o episódio terminar e usa o retorno observado G para
atualizar Q, por média incremental (versão *every-visit*).

## Regra de atualização (ao fim do episódio)
```
G ← r_t + γ · G        (calculado de trás para frente)
N[s,a] ← N[s,a] + 1
Q[s,a] ← Q[s,a] + (G − Q[s,a]) / N[s,a]
```

## Implementação
`rl_foundations/agents/monte_carlo.py`. É o algoritmo que justifica o hook
`on_episode_end()` da interface `Agent`: `learn` apenas acumula as transições do episódio;
o aprendizado acontece em `on_episode_end`, percorrendo o episódio de trás para frente.
O `Trainer` não precisa saber que este agente é diferente — a abstração não vaza.

## Resultado
![GridWorld](../results/tabular_gridworld.png)

# DQN (Deep Q-Network)

**Família:** RL profundo baseado em valor.

## Ideia
Substitui a tabela Q por uma rede neural (MLP) que estima Q(s,·) para observações
contínuas. Estabiliza o treino com dois mecanismos:
- **Experience replay:** amostra minibatches de transições passadas (quebra a correlação
  temporal entre amostras consecutivas).
- **Rede-alvo (target network):** uma cópia defasada da rede, usada para calcular o alvo,
  sincronizada periodicamente — evita o "alvo móvel".

## Alvo de treino
```
y = r + γ · maxₐ' Q_target(s',a') · (1−done)
loss = MSE( Q(s,a), y )
```

## Implementação
`rl_foundations/agents/dqn.py` — PyTorch, MLP 2×128 ReLU, otimizador Adam, buffer de
replay e sincronização periódica da rede-alvo. Mantém a mesma interface `Agent` dos
algoritmos tabulares.

## Resultado
Treinado em CartPole-v1, o agente atinge o retorno máximo do ambiente (**500/500**) na
avaliação — bem acima do baseline aleatório (~20).

![CartPole](../results/dqn_cartpole.png)

# Q-Learning

**Família:** controle por diferença temporal (TD), *off-policy*.

## Ideia
Aprende a função de valor-ação ótima Q*(s,a) independentemente da política seguida,
usando o valor da MELHOR ação no próximo estado.

## Regra de atualização
```
Q[s,a] ← Q[s,a] + α · ( r + γ · maxₐ' Q[s',a'] · (1−done) − Q[s,a] )
```

## Implementação
`rl_foundations/agents/q_learning.py` — tabela Q em NumPy, exploração ε-greedy com
decaimento linear por episódio (`on_episode_end`).

## Resultado
No CliffWalking, o Q-Learning aprende o caminho ótimo (rente ao penhasco), obtendo
retorno melhor que o SARSA — o contraste clássico entre métodos *off-policy* e *on-policy*.

![GridWorld](../results/tabular_gridworld.png)
![CliffWalking](../results/tabular_cliffwalking.png)

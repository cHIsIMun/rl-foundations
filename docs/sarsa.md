# SARSA

**Família:** controle por diferença temporal (TD), *on-policy*.

## Ideia
Diferente do Q-Learning, atualiza usando a ação REALMENTE escolhida pela política atual
no próximo estado (a'), não o máximo. Por isso aprende uma política mais "conservadora":
em CliffWalking, evita a beira do penhasco e segue um caminho mais seguro.

## Regra de atualização
```
Q[s,a] ← Q[s,a] + α · ( r + γ · Q[s',a'] · (1−done) − Q[s,a] )
```
onde a' é escolhido ε-greedy a partir de s'.

## Implementação
`rl_foundations/agents/sarsa.py`. Para manter a interface `learn(transition)`, a próxima
ação a' é amostrada dentro do próprio `learn`.

## Resultado
No experimento de CliffWalking deste repositório, o SARSA termina com retorno de avaliação
mais negativo que o Q-Learning — não por ser pior, mas por aprender o caminho seguro
(longe do penhasco), que é mais longo. É a demonstração prática de *on-policy* vs *off-policy*.

![CliffWalking](../results/tabular_cliffwalking.png)

from __future__ import annotations
import numpy as np
from rl_foundations.agents.tabular import TabularAgent
from rl_foundations.core.types import Transition


class Sarsa(TabularAgent):
    """On-policy temporal-difference control (SARSA).

    A ação de bootstrap a' é amostrada da política ε-greedy dentro de learn(),
    não acoplada à próxima ação executada pelo Trainer. O alvo continua sendo um
    estimador on-policy não-enviesado de E[Q(s',a')] sob a política ε-greedy
    (estilo expected/sampled-SARSA), e converge corretamente.
    """

    def _epsilon_greedy(self, state, greedy: bool) -> int:
        if not greedy and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        return int(np.argmax(self.Q[state]))

    def learn(self, transition: Transition) -> None:
        s, a, r, s2, done = (transition.state, transition.action,
                             transition.reward, transition.next_state, transition.done)
        if done:
            next_value = 0.0
        else:
            next_action = self._epsilon_greedy(s2, greedy=False)
            next_value = float(self.Q[s2, next_action])
        target = r + self.gamma * next_value
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

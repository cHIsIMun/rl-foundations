from __future__ import annotations
import numpy as np
from rl_foundations.agents.tabular import TabularAgent
from rl_foundations.core.types import Transition


class QLearning(TabularAgent):
    """Off-policy temporal-difference control (Q-Learning)."""

    def learn(self, transition: Transition) -> None:
        s, a, r, s2, done = (transition.state, transition.action,
                             transition.reward, transition.next_state, transition.done)
        best_next = 0.0 if done else float(np.max(self.Q[s2]))
        target = r + self.gamma * best_next
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

from __future__ import annotations
import numpy as np
from rl_foundations.core.agent import Agent
from rl_foundations.core.types import Transition


class QLearning(Agent):
    """Off-policy temporal-difference control (Q-Learning)."""

    def __init__(self, n_states: int, n_actions: int, alpha: float = 0.1,
                 gamma: float = 0.99, epsilon: float = 1.0,
                 epsilon_min: float = 0.01, epsilon_decay_episodes: int = 500,
                 seed: int | None = None):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self._decay = (epsilon - epsilon_min) / max(1, epsilon_decay_episodes)
        self.Q = np.zeros((n_states, n_actions), dtype=float)
        self._rng = np.random.default_rng(seed)

    def act(self, state, *, greedy: bool = False):
        if not greedy and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        return int(np.argmax(self.Q[state]))

    def learn(self, transition: Transition) -> None:
        s, a, r, s2, done = (transition.state, transition.action,
                             transition.reward, transition.next_state, transition.done)
        best_next = 0.0 if done else float(np.max(self.Q[s2]))
        target = r + self.gamma * best_next
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def on_episode_end(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon - self._decay)

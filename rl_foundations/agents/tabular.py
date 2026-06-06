from __future__ import annotations
import numpy as np
from rl_foundations.core.agent import Agent
from rl_foundations.core.types import Transition


class TabularAgent(Agent):
    """Base class for tabular control agents.

    Centralizes the shared machinery used by Q-Learning, SARSA and Monte Carlo:
    the action-value table ``self.Q``, a per-agent random generator, the
    ε-greedy ``act`` policy, and the linear epsilon decay in ``on_episode_end``.
    Subclasses only implement the algorithm-specific ``learn`` (and may override
    the hooks they need).
    """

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
        raise NotImplementedError

    def on_episode_end(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon - self._decay)

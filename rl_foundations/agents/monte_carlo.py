from __future__ import annotations
import numpy as np
from rl_foundations.core.agent import Agent
from rl_foundations.core.types import Transition


class MonteCarlo(Agent):
    """Every-visit Monte Carlo control with incremental averaging.

    Buffers a full episode through learn(), then updates Q in on_episode_end()
    using the observed returns. This is why the Agent interface exposes the hook.
    """

    def __init__(self, n_states: int, n_actions: int, gamma: float = 0.99,
                 epsilon: float = 1.0, epsilon_min: float = 0.01,
                 epsilon_decay_episodes: int = 500, seed: int | None = None):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self._decay = (epsilon - epsilon_min) / max(1, epsilon_decay_episodes)
        self.Q = np.zeros((n_states, n_actions), dtype=float)
        self._counts = np.zeros((n_states, n_actions), dtype=int)
        self._episode: list[Transition] = []
        self._rng = np.random.default_rng(seed)

    def act(self, state, *, greedy: bool = False):
        if not greedy and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        return int(np.argmax(self.Q[state]))

    def learn(self, transition: Transition) -> None:
        self._episode.append(transition)

    def on_episode_end(self) -> None:
        g = 0.0
        for t in reversed(self._episode):
            g = t.reward + self.gamma * g
            self._counts[t.state, t.action] += 1
            n = self._counts[t.state, t.action]
            self.Q[t.state, t.action] += (g - self.Q[t.state, t.action]) / n
        self._episode.clear()
        self.epsilon = max(self.epsilon_min, self.epsilon - self._decay)

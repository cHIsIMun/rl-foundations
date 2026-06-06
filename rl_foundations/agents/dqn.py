from __future__ import annotations
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
from rl_foundations.core.agent import Agent
from rl_foundations.core.types import Transition


class _MLP(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DQN(Agent):
    """Deep Q-Network: MLP + experience replay + target network."""

    def __init__(self, obs_dim: int, n_actions: int, alpha: float = 1e-3,
                 gamma: float = 0.99, epsilon: float = 1.0, epsilon_min: float = 0.01,
                 epsilon_decay_episodes: int = 500, buffer_size: int = 10_000,
                 batch_size: int = 64, warmup: int = 1_000, target_sync: int = 500,
                 hidden: int = 128, seed: int | None = None):
        self.n_actions = n_actions
        self._rng = np.random.default_rng(seed)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self._decay = (epsilon - epsilon_min) / max(1, epsilon_decay_episodes)
        self.batch_size = batch_size
        self.warmup = warmup
        self.target_sync = target_sync

        self.q_net = _MLP(obs_dim, n_actions, hidden)
        self.target_net = _MLP(obs_dim, n_actions, hidden)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=alpha)
        self.buffer: deque = deque(maxlen=buffer_size)
        self._steps = 0

    def act(self, state, *, greedy: bool = False):
        if not greedy and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        with torch.no_grad():
            s = torch.as_tensor(np.asarray(state), dtype=torch.float32).unsqueeze(0)
            return int(self.q_net(s).argmax(dim=1).item())

    def learn(self, transition: Transition) -> None:
        self.buffer.append(transition)
        self._steps += 1
        if len(self.buffer) < max(self.warmup, self.batch_size):
            return
        batch = random.sample(self.buffer, self.batch_size)
        states = torch.as_tensor(np.array([t.state for t in batch]), dtype=torch.float32)
        actions = torch.as_tensor([t.action for t in batch], dtype=torch.int64).unsqueeze(1)
        rewards = torch.as_tensor([t.reward for t in batch], dtype=torch.float32).unsqueeze(1)
        next_states = torch.as_tensor(np.array([t.next_state for t in batch]), dtype=torch.float32)
        dones = torch.as_tensor([float(t.done) for t in batch], dtype=torch.float32).unsqueeze(1)

        q = self.q_net(states).gather(1, actions)
        with torch.no_grad():
            max_next = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target = rewards + self.gamma * max_next * (1.0 - dones)
        loss = nn.functional.mse_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self._steps % self.target_sync == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def on_episode_end(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon - self._decay)

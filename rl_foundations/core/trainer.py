from __future__ import annotations
from rl_foundations.core.agent import Agent
from rl_foundations.core.types import Transition, History
from rl_foundations.utils.seeding import set_global_seed


class Trainer:
    """Drives an Agent through an environment. Algorithm-agnostic."""

    def __init__(self, agent: Agent, env, seed: int = 0):
        self.agent = agent
        self.env = env
        self.seed = seed

    def train(self, num_episodes: int, max_steps: int = 500) -> History:
        set_global_seed(self.seed)
        history = History()
        for ep in range(num_episodes):
            state, _ = self.env.reset(seed=self.seed + ep)
            total, steps = 0.0, 0
            for _ in range(max_steps):
                action = self.agent.act(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                self.agent.learn(Transition(state, action, reward, next_state, done))
                state = next_state
                total += reward
                steps += 1
                if done:
                    break
            self.agent.on_episode_end()
            history.add(episode_return=total, length=steps)
        return history

    def evaluate(self, num_episodes: int, max_steps: int = 500) -> float:
        set_global_seed(self.seed)
        returns = []
        for ep in range(num_episodes):
            state, _ = self.env.reset(seed=10_000 + self.seed + ep)
            total = 0.0
            for _ in range(max_steps):
                action = self.agent.act(state, greedy=True)
                state, reward, terminated, truncated, _ = self.env.step(action)
                total += reward
                if terminated or truncated:
                    break
            returns.append(total)
        return sum(returns) / len(returns) if returns else 0.0

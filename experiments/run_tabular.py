"""Compare Q-Learning, SARSA, and Monte Carlo on CliffWalking and the authored GridWorld.

Run: uv run python experiments/run_tabular.py
Saves: results/tabular_gridworld.png, results/tabular_cliffwalking.png
"""
from __future__ import annotations
import gymnasium as gym
from rl_foundations.agents.q_learning import QLearning
from rl_foundations.agents.sarsa import Sarsa
from rl_foundations.agents.monte_carlo import MonteCarlo
from rl_foundations.core.trainer import Trainer
from rl_foundations.envs.gridworld import GridWorld
from rl_foundations.utils.plotting import plot_learning_curves

EPISODES = 500
SEED = 0


def run_on(make_env, n_states, n_actions, out_path, title, episodes=EPISODES):
    agents = {
        "Q-Learning": QLearning(n_states, n_actions, alpha=0.5, gamma=0.95,
                                epsilon=1.0, epsilon_decay_episodes=int(episodes * 0.7)),
        "SARSA": Sarsa(n_states, n_actions, alpha=0.5, gamma=0.95,
                       epsilon=1.0, epsilon_decay_episodes=int(episodes * 0.7)),
        "Monte Carlo": MonteCarlo(n_states, n_actions, gamma=0.95,
                                  epsilon=1.0, epsilon_decay_episodes=int(episodes * 0.7)),
    }
    histories = {}
    for name, agent in agents.items():
        hist = Trainer(agent, make_env(), seed=SEED).train(num_episodes=episodes, max_steps=200)
        mean = Trainer(agent, make_env(), seed=SEED).evaluate(num_episodes=10, max_steps=200)
        print(f"{title} | {name}: eval mean return = {mean:.2f}")
        histories[name] = hist
    plot_learning_curves(histories, out_path=out_path, window=25, title=title)
    print(f"saved {out_path}")


def main():
    run_on(lambda: GridWorld(n=5), 25, 4,
           "results/tabular_gridworld.png", "Tabular agents — GridWorld 5x5")
    run_on(lambda: gym.make("CliffWalking-v1"), 48, 4,
           "results/tabular_cliffwalking.png", "Tabular agents — CliffWalking",
           episodes=500)


if __name__ == "__main__":
    main()

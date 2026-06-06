"""Train DQN on CartPole-v1 and plot the learning curve.

Run: uv run python experiments/run_dqn.py
Saves: results/dqn_cartpole.png
"""
from __future__ import annotations
import gymnasium as gym
from rl_foundations.agents.dqn import DQN
from rl_foundations.core.trainer import Trainer
from rl_foundations.utils.plotting import plot_learning_curves

EPISODES = 400
SEED = 0


def main():
    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = DQN(obs_dim=obs_dim, n_actions=n_actions, alpha=1e-3, gamma=0.99,
                epsilon=1.0, epsilon_min=0.01, epsilon_decay_episodes=int(EPISODES * 0.6),
                buffer_size=20_000, batch_size=64, warmup=1_000, target_sync=500)
    hist = Trainer(agent, env, seed=SEED).train(num_episodes=EPISODES, max_steps=500)
    mean = Trainer(agent, gym.make("CartPole-v1"), seed=SEED).evaluate(num_episodes=10, max_steps=500)
    print(f"DQN CartPole: eval mean return = {mean:.1f}")
    plot_learning_curves({"DQN": hist}, out_path="results/dqn_cartpole.png",
                         window=20, title="DQN — CartPole-v1")
    print("saved results/dqn_cartpole.png")


if __name__ == "__main__":
    main()

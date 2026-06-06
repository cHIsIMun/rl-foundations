import numpy as np
from rl_foundations.agents.monte_carlo import MonteCarlo
from rl_foundations.core.types import Transition
from rl_foundations.core.trainer import Trainer
from rl_foundations.envs.gridworld import GridWorld


def test_learn_buffers_until_episode_end():
    agent = MonteCarlo(n_states=2, n_actions=2, gamma=1.0, epsilon=0.0)
    agent.learn(Transition(0, 1, 2.0, 1, False))
    assert np.allclose(agent.Q, 0.0)


def test_episode_end_updates_q_toward_return():
    agent = MonteCarlo(n_states=2, n_actions=2, gamma=1.0, epsilon=0.0)
    agent.learn(Transition(0, 1, 3.0, 1, True))
    agent.on_episode_end()
    assert np.isclose(agent.Q[0, 1], 3.0)


def test_monte_carlo_solves_small_gridworld():
    env = GridWorld(n=4)
    agent = MonteCarlo(n_states=16, n_actions=4, gamma=0.95,
                       epsilon=1.0, epsilon_min=0.01, epsilon_decay_episodes=600)
    Trainer(agent, env, seed=0).train(num_episodes=800, max_steps=100)
    mean_return = Trainer(agent, env, seed=0).evaluate(num_episodes=5, max_steps=100)
    assert mean_return >= 3.0

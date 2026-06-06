import numpy as np
from rl_foundations.agents.sarsa import Sarsa
from rl_foundations.core.types import Transition
from rl_foundations.core.trainer import Trainer
from rl_foundations.envs.gridworld import GridWorld


def test_update_uses_next_action_value_not_max():
    agent = Sarsa(n_states=2, n_actions=2, alpha=0.5, gamma=1.0, epsilon=0.0)
    agent.Q[1] = np.array([2.0, 8.0])
    agent.learn(Transition(0, 0, 0.0, 1, False))
    assert np.isclose(agent.Q[0, 0], 4.0)


def test_done_transition_ignores_bootstrap():
    agent = Sarsa(n_states=2, n_actions=2, alpha=1.0, gamma=1.0, epsilon=0.0)
    agent.learn(Transition(0, 0, 5.0, 1, True))
    assert np.isclose(agent.Q[0, 0], 5.0)


def test_sarsa_solves_small_gridworld():
    env = GridWorld(n=4)
    agent = Sarsa(n_states=16, n_actions=4, alpha=0.5, gamma=0.95,
                  epsilon=1.0, epsilon_min=0.01, epsilon_decay_episodes=300)
    Trainer(agent, env, seed=0).train(num_episodes=400, max_steps=100)
    mean_return = Trainer(agent, env, seed=0).evaluate(num_episodes=5, max_steps=100)
    assert mean_return >= 4.0

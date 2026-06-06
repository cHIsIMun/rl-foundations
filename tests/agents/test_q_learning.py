import numpy as np
from rl_foundations.agents.q_learning import QLearning
from rl_foundations.core.types import Transition
from rl_foundations.core.trainer import Trainer
from rl_foundations.envs.gridworld import GridWorld


def test_update_moves_q_toward_target():
    agent = QLearning(n_states=2, n_actions=2, alpha=0.5, gamma=1.0, epsilon=0.0)
    agent.learn(Transition(0, 0, 10.0, 1, True))
    assert np.isclose(agent.Q[0, 0], 5.0)  # 0 + 0.5*(10 - 0)


def test_update_uses_max_when_not_done():
    agent = QLearning(n_states=2, n_actions=2, alpha=0.5, gamma=1.0, epsilon=0.0)
    agent.Q[1] = np.array([2.0, 8.0])
    agent.learn(Transition(0, 0, 0.0, 1, False))
    assert np.isclose(agent.Q[0, 0], 4.0)  # 0 + 0.5*(0 + 1.0*max(2,8) - 0)


def test_greedy_act_picks_argmax():
    agent = QLearning(n_states=2, n_actions=2, epsilon=0.0)
    agent.Q[0] = np.array([1.0, 5.0])
    assert agent.act(0, greedy=True) == 1


def test_qlearning_solves_small_gridworld():
    env = GridWorld(n=4)
    agent = QLearning(n_states=16, n_actions=4, alpha=0.5, gamma=0.95,
                      epsilon=1.0, epsilon_min=0.01, epsilon_decay_episodes=300)
    Trainer(agent, env, seed=0).train(num_episodes=400, max_steps=100)
    mean_return = Trainer(agent, env, seed=0).evaluate(num_episodes=5, max_steps=100)
    assert mean_return >= 4.0

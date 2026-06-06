from rl_foundations.core.trainer import Trainer
from rl_foundations.core.agent import Agent
from rl_foundations.envs.gridworld import GridWorld


class GoRightDown(Agent):
    """Deterministic agent: alternates right/down. Records calls."""
    def __init__(self):
        self.learn_calls = 0
        self.episode_ends = 0
    def act(self, state, *, greedy=False):
        return 1  # always right
    def learn(self, transition):
        self.learn_calls += 1
    def on_episode_end(self):
        self.episode_ends += 1


def test_trainer_runs_episodes_and_returns_history():
    env = GridWorld(n=3)
    agent = GoRightDown()
    history = Trainer(agent, env, seed=0).train(num_episodes=2, max_steps=10)
    assert len(history.returns) == 2
    assert len(history.lengths) == 2
    assert agent.episode_ends == 2
    assert agent.learn_calls >= 2


def test_trainer_evaluate_uses_greedy_and_reports_mean():
    class Solver(Agent):
        def __init__(self):
            self.steps = 0
        def act(self, state, *, greedy=False):
            return 1 if state == 0 else 2
        def learn(self, transition):
            pass
    env = GridWorld(n=2)
    mean_return = Trainer(Solver(), env, seed=0).evaluate(num_episodes=3, max_steps=10)
    assert mean_return == 9.0

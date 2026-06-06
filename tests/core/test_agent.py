import pytest
from rl_foundations.core.agent import Agent
from rl_foundations.core.types import Transition


def test_agent_is_abstract():
    with pytest.raises(TypeError):
        Agent()  # cannot instantiate abstract class


def test_concrete_agent_with_defaults():
    class Dummy(Agent):
        def act(self, state, *, greedy=False):
            return 0
        def learn(self, transition):
            self.last = transition

    a = Dummy()
    assert a.act(123) == 0
    a.on_episode_end()  # default no-op
    t = Transition(0, 0, 1.0, 1, True)
    a.learn(t)
    assert a.last is t

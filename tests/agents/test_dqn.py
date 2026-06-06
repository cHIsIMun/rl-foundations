import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rl_foundations.agents.dqn import DQN
from rl_foundations.core.types import Transition


def test_act_returns_valid_action():
    agent = DQN(obs_dim=4, n_actions=2, epsilon=0.0, buffer_size=100, batch_size=8)
    a = agent.act(np.zeros(4, dtype=np.float32))
    assert a in (0, 1)


def test_learn_warms_up_then_trains_without_error():
    agent = DQN(obs_dim=4, n_actions=2, epsilon=1.0, buffer_size=100,
                batch_size=8, warmup=10, target_sync=5)
    rng = np.random.default_rng(0)
    for i in range(40):
        s = rng.standard_normal(4).astype(np.float32)
        s2 = rng.standard_normal(4).astype(np.float32)
        agent.learn(Transition(s, i % 2, 1.0, s2, i % 7 == 0))
    for p in agent.q_net.parameters():
        assert torch.isfinite(p).all()


def test_greedy_act_is_deterministic():
    agent = DQN(obs_dim=4, n_actions=2, epsilon=0.0)
    s = np.ones(4, dtype=np.float32)
    assert agent.act(s, greedy=True) == agent.act(s, greedy=True)

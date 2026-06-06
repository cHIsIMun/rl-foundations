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


def test_target_net_syncs():
    agent = DQN(obs_dim=4, n_actions=2, epsilon=1.0, buffer_size=100,
                batch_size=4, warmup=8, target_sync=4, seed=0)
    rng = np.random.default_rng(0)
    # Feed enough transitions to perform multiple updates past warmup so that
    # at least one target_sync boundary is crossed.
    for i in range(40):
        s = rng.standard_normal(4).astype(np.float32)
        s2 = rng.standard_normal(4).astype(np.float32)
        agent.learn(Transition(s, i % 2, 1.0, s2, i % 7 == 0))
    q_sd = agent.q_net.state_dict()
    t_sd = agent.target_net.state_dict()
    for key in q_sd:
        assert torch.equal(q_sd[key], t_sd[key])


def test_no_training_before_warmup():
    agent = DQN(obs_dim=4, n_actions=2, epsilon=1.0, buffer_size=100,
                batch_size=4, warmup=1000, target_sync=4, seed=0)
    before = [p.detach().clone() for p in agent.q_net.parameters()]
    rng = np.random.default_rng(0)
    for i in range(20):  # far fewer than warmup
        s = rng.standard_normal(4).astype(np.float32)
        s2 = rng.standard_normal(4).astype(np.float32)
        agent.learn(Transition(s, i % 2, 1.0, s2, False))
    after = list(agent.q_net.parameters())
    for b, a in zip(before, after):
        assert torch.equal(b, a)

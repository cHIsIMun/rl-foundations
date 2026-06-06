from rl_foundations.core.types import Transition, History


def test_transition_fields():
    t = Transition(state=0, action=1, reward=2.0, next_state=3, done=False)
    assert t.state == 0
    assert t.action == 1
    assert t.reward == 2.0
    assert t.next_state == 3
    assert t.done is False


def test_history_records_and_summarizes():
    h = History()
    h.add(episode_return=1.0, length=5)
    h.add(episode_return=3.0, length=7)
    assert h.returns == [1.0, 3.0]
    assert h.lengths == [5, 7]
    assert h.mean_return() == 2.0


def test_history_mean_return_empty():
    assert History().mean_return() == 0.0

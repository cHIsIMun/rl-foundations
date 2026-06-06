from rl_foundations.envs.gridworld import GridWorld


def test_reset_returns_start_state():
    env = GridWorld(n=4)
    obs, info = env.reset(seed=0)
    assert obs == 0  # top-left
    assert env.observation_space.n == 16
    assert env.action_space.n == 4


def test_step_right_moves_one_cell():
    env = GridWorld(n=4)
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(1)  # right
    assert obs == 1
    assert reward == -1.0
    assert terminated is False


def test_wall_keeps_position():
    env = GridWorld(n=4)
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(0)  # up from row 0
    assert obs == 0  # cannot move up; stays
    assert reward == -1.0


def test_reaching_goal_terminates_with_reward():
    env = GridWorld(n=2)
    env.reset(seed=0)            # state 0 = (0,0)
    env.step(1)                  # right -> (0,1) = state 1
    obs, reward, terminated, truncated, info = env.step(2)  # down -> (1,1) = goal
    assert obs == 3
    assert reward == 10.0
    assert terminated is True

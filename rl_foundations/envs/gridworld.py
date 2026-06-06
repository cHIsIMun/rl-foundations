from __future__ import annotations
import gymnasium as gym
from gymnasium import spaces


class GridWorld(gym.Env):
    """Deterministic n x n grid. Start top-left, goal bottom-right.

    States: integer row*n + col. Actions: 0=up,1=right,2=down,3=left.
    Reward: -1 per step, +10 on reaching the goal (terminates).
    """

    metadata = {"render_modes": []}

    def __init__(self, n: int = 4):
        super().__init__()
        self.n = n
        self.observation_space = spaces.Discrete(n * n)
        self.action_space = spaces.Discrete(4)
        self._row = 0
        self._col = 0

    def _state(self) -> int:
        return self._row * self.n + self._col

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._row = 0
        self._col = 0
        return self._state(), {}

    def step(self, action: int):
        if action == 0:      # up
            self._row = max(0, self._row - 1)
        elif action == 1:    # right
            self._col = min(self.n - 1, self._col + 1)
        elif action == 2:    # down
            self._row = min(self.n - 1, self._row + 1)
        elif action == 3:    # left
            self._col = max(0, self._col - 1)
        else:
            raise ValueError(f"invalid action: {action}")

        at_goal = (self._row == self.n - 1) and (self._col == self.n - 1)
        reward = 10.0 if at_goal else -1.0
        terminated = at_goal
        return self._state(), reward, terminated, False, {}

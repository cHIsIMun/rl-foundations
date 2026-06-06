from __future__ import annotations
from abc import ABC, abstractmethod
from rl_foundations.core.types import Transition


class Agent(ABC):
    """Common interface every RL algorithm implements.

    The Trainer drives the agent through this interface only, so it never
    needs to know which algorithm is running.
    """

    @abstractmethod
    def act(self, state, *, greedy: bool = False):
        """Return an action for `state`. greedy=True disables exploration."""
        raise NotImplementedError

    @abstractmethod
    def learn(self, transition: Transition) -> None:
        """Update the agent from one transition (s, a, r, s', done)."""
        raise NotImplementedError

    def on_episode_end(self) -> None:
        """Hook called at the end of each episode. Default: no-op.

        Monte Carlo overrides this to learn from the full episode.
        """
        return None

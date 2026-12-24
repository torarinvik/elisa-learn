"""Choosing how far ahead to look."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Final

from .._callers import Closed, Gone, refuse_own
from .._handles import Handle, done
from .._library_calls import lend, quick, real, sizing, whole
from ._bandits import Bandit

if TYPE_CHECKING:
    from collections.abc import Iterable

    from typing_extensions import Self

    from .._reward._actor_critic import ActorCritic
    from .._types import FilePath

_TURN: Final = 33


class HorizonChooser(Closed):
    """Learn which of a learner's critics should teach its policy now.

    The critics look ahead by different discounts. Whichever teaches, every
    choice is scored by the same return, discounted by `gamma`, so learning
    to look less far ahead can never pass for doing better. Call begin() at
    the start of an episode, reward() for each reward, and end() at its end.

    The choice is made by draws from what is known of each critic, picked by
    `seed`, or by a copy of a `bandit` of your own that takes no context.
    """

    names: tuple[str, ...]
    tuner = Gone("the library keeps the choices; episodes and returns tell of them")

    def __init__(self, learner: ActorCritic, names: Iterable[str] | None = None, *, gamma: float = 0.99,
                 bandit: Bandit | None = None, seed: int = 0) -> None:
        self._name(learner, names)
        if bandit is None:
            self._handle = Handle("horizon", whole(len(self.names)), real(gamma), whole(seed))
        else:
            refuse_own(bandit, Bandit, ("choose", "learn", "mean", "best"),
                       "the chooser copies what the bandit knows; for a rule of your own, use a Tuner, or SettingChoice in Elisa, and set_critic_mix()")
            if bandit.arms != len(self.names):
                raise ValueError("the bandit needs an arm for each critic")
            self._handle = Handle("horizon", *lend(bandit.cells()), real(gamma), how="over")

    def _name(self, learner: ActorCritic, names: Iterable[str] | None) -> None:
        self._learner = learner
        self.names: tuple[str, ...] = tuple(learner.critic_mix if names is None else names)
        if not self.names or not set(self.names) <= set(learner.critic_mix) or len(set(self.names)) < len(self.names):
            raise ValueError("names must be some of the learner's critics, each once")

    @classmethod
    def load(cls, path: FilePath, learner: ActorCritic, names: Iterable[str] | None = None) -> Self:
        """The chooser that a file holds, for a learner with the same critics. An episode that had begun goes on."""
        chooser = cls.__new__(cls)
        chooser._name(learner, names)
        chooser._handle = Handle.load("horizon", path)
        if sizing("horizon_critics")(chooser._handle.number) != len(chooser.names):
            raise ValueError("the file is of a chooser among another number of critics")
        return chooser

    def save(self, path: FilePath) -> None:
        """Keep the chooser in a file, for load(). The learner has a checkpoint of its own."""
        self._handle.save(path)

    def begin(self) -> str:
        """Choose a critic for the next episode and return its name."""
        critic, weights = array("I", (0,)), array("d", bytes(8 * len(self.names)))
        self._done(quick("horizon_start")(self._handle.number, *lend(critic), *lend(weights)),
                   "end() the current episode before beginning another")
        self._learner.set_critic_mix(dict(zip(self.names, weights)))
        return self.names[critic[0]]

    def reward(self, reward: float, *, elapsed: float = 1.0) -> None:
        """Take in a reward that took `elapsed` steps."""
        self._done(quick("horizon_reward")(self._handle.number, real(reward), real(elapsed)),
                   "begin() an episode before its rewards")

    def end(self) -> float:
        """Score the choice by the episode's return, and return that."""
        earned = array("d", (0.0,))
        self._done(quick("horizon_finish")(self._handle.number, *lend(earned)), "begin() an episode before ending it")
        return earned[0]

    @property
    def best(self) -> str:
        """The critic whose episodes brought the most on average."""
        critic = array("I", (0,))
        done(quick("horizon_best")(self._handle.number, *lend(critic)))
        return self.names[critic[0]]

    @property
    def episodes(self) -> dict[str, float]:
        """How many episodes each critic taught, of which older ones count less if the bandit forgets."""
        return dict(zip(self.names, self._results()[0]))

    @property
    def returns(self) -> dict[str, float]:
        """What each critic's episodes brought on average, or zero before its first."""
        return dict(zip(self.names, self._results()[1]))

    def _results(self) -> tuple[array[float], array[float]]:
        episodes, returns = (array("d", bytes(8 * len(self.names))) for _ in range(2))
        done(quick("horizon_results")(self._handle.number, *lend(episodes), *lend(returns)))
        return episodes, returns

    @staticmethod
    def _done(status: int, turn: str) -> None:
        if status == _TURN:
            raise RuntimeError(turn)
        done(status)

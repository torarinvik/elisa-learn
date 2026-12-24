"""Learning how reward to come is spread out, and choosing by as much of that as is wanted."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint32
from operator import index
from random import Random
from typing import TYPE_CHECKING, Any, Final

from .._arguments import _finite_fp32
from .._callers import refuse_own
from .._credit import RowTrainer, SlowCopy
from .._credit._buffers import flat, frames_view, zeros
from .._library_calls import _NOTHING, fields, lend, quick, real
from .._owned import at_home
from ._critics import unit_interval
from ._rollout_rule import teaching

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import SupportsIndex

    from typing_extensions import Unpack

    from .._network import MultilayerGLE
    from .._types import Floats, Numbers, RowOptions


# Why the library refused: its statuses.
_REFUSED: Final = {2: "the quantiles are no longer numbers", 11: "a critic's network keeps no time constants of its own"}

_UNLIKE: Final = "inputs must match the network's dimensions"


class _Aims(Structure):
    """`ElisaLearnQuantileAims`."""

    _fields_ = [*fields(c_double, "discount", "low", "high", "knee", "pace"), *fields(c_uint32, "actions", "threads")]


def _lent_choices(values: Iterable[int] | None) -> tuple[Any, Any]:
    if values is None:
        return _NOTHING
    return lend(values if type(values) is array and values.typecode == "I" else array("I", values))


def _checked(status: int, reason: str) -> None:
    if status:
        raise ValueError(_REFUSED.get(status, reason))


class QuantileCritic:
    """Learn how all the reward to come may turn out for each action, not only its average.

    network reads an observation and has some quantiles for each action, the
    first action's first: values that the reward falls below with evenly
    spaced probabilities. learn() teaches it from transitions, seen just
    now or long ago, whatever chose the actions.

    outcomes says which of them count where the critic chooses, as a range
    from the worst, zero, to the best, one. (0, 1) is the average,
    (0, 0.1) the worst tenth, which a careful learner goes by (the
    conditional value at risk), and (0.9, 1) the best tenth.
    """

    def __init__(self, network: MultilayerGLE, *, actions: SupportsIndex = 1, gamma: float = 0.99,
                 outcomes: tuple[float, float] = (0.0, 1.0), slow_rate: float = 0.01, knee: float = 1.0, seed: int = 0,
                 **options: Unpack[RowOptions]) -> None:
        self.trainer: RowTrainer = RowTrainer(network, **options)
        width = network._layers[-1].outputs
        self.actions: int = int(actions)
        if self.actions < 1 or width % self.actions:
            raise ValueError("the last layer must have as many quantiles for each action")
        self.quantile_count: int = width // self.actions
        self._slow = SlowCopy(network, rate=slow_rate)
        if not 0.0 < _finite_fp32(knee, "knee"):
            raise ValueError("knee must be positive")
        self._aims = _Aims(unit_interval(gamma, "gamma"), 0.0, 1.0, knee, self._slow.rate, self.actions, self.trainer._threads)
        # The random numbers of Random(seed), which the library draws from here.
        self._draws = array("d", (*Random(seed).getstate()[1], 0.0, 0.0))
        self.outcomes = outcomes

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Take over a copy or a pickle, also one from when the aims had names instead of places."""
        self.__dict__.update(state)
        aims, outcomes = self._aims, state.pop("_outcomes", None)
        if isinstance(aims, dict):
            self.__dict__.pop("_outcomes", None)
            self._aims = _Aims(aims["discount"], *outcomes, aims["knee"], aims["pace"], aims["actions"], aims["threads"])

    @property
    def outcomes(self) -> tuple[float, float]:
        """Which outcomes count, as a range from the worst, zero, to the best, one."""
        return self._aims.low, self._aims.high

    @outcomes.setter
    def outcomes(self, outcomes: tuple[float, float]) -> None:
        low, high = map(float, outcomes)
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("outcomes must be a range within zero and one")
        self._aims.low, self._aims.high = low, high

    def quantiles(self, observations: Numbers) -> memoryview[float]:
        """How reward may turn out: an array of shape (rows, actions, quantiles)."""
        found = self.trainer.rows(flat(observations, "observations"))
        return frames_view(found, (len(found) // (self.actions * self.quantile_count), self.actions,
                                   self.quantile_count))

    def _rows(self, inputs: Numbers, name: str) -> tuple[Floats, int]:
        """Rows of what the network reads as one buffer, and how many they are."""
        packed = flat(inputs, name)
        rows, left = divmod(len(packed), self.trainer._inputs)
        if left or not rows:
            raise ValueError("inputs must be whole rows")
        return packed, rows

    def values(self, observations: Numbers) -> memoryview[float]:
        """What each action is worth by the outcomes that count: an array of shape (rows, actions)."""
        seen, rows = self._rows(observations, "observations")
        network, values = self.trainer.network, zeros(rows * self.actions)
        _checked(quick("quantile_values")(*at_home(network).lent(), byref(self._aims), *lend(seen), *lend(values)), _UNLIKE)
        network._block_learner.continues = False
        return frames_view(values, (rows, self.actions))

    def choose(self, observations: Numbers, *, explore: float = 0.0) -> array[int]:
        """The best action for each row of observations, or any at all with the probability `explore`."""
        seen, rows = self._rows(observations, "observations")
        network, chosen = self.trainer.network, array("I", bytes(4 * rows))
        explore = unit_interval(explore, "explore")
        _checked(quick("quantile_choose")(*at_home(network).lent(), *lend(self._draws), byref(self._aims), real(explore),
                                          *lend(seen), *lend(chosen)), _UNLIKE)
        network._block_learner.continues = False
        return chosen

    def _plain_trainer(self) -> RowTrainer:
        refuse_own(self.trainer, RowTrainer, ("rows", "backward", "step"), "learn() runs its network in one call of the library's")
        return self.trainer

    def learn(self, eta: float, observations: Numbers, taken: Iterable[int], rewards: Numbers, following: Numbers, *,
              ended: Iterable[int] | None = None, elapsed: Iterable[float] | None = None,
              then: Iterable[int] | None = None, batches: SupportsIndex = 1) -> float:
        """Learn from transitions, and return how far off the quantiles were.

        Each row has an observation, the action taken, the reward and the
        observation that followed. ended marks the rows that nothing
        followed, elapsed gives how many discounted steps each took, and
        `then` the action taken next where that was not the best one. The
        rows can be several equal batches, one after another. One native call
        then learns from each in turn, and the answer is their mean.
        """
        rule, own = teaching(self._plain_trainer(), eta)
        copy, losses = at_home(self._slow.network), array("d", bytes(8 * max(index(batches), 0)))
        status = quick("quantile_learn")(
            *own.lent(), *copy.lent(), byref(self._aims), byref(rule), *lend(self._rows(observations, "observations")[0]),
            *_lent_choices(taken), *lend(flat(rewards, "rewards")), *lend(self._rows(following, "following")[0]),
            *_lent_choices(ended), *(_NOTHING if elapsed is None else lend(array("f", elapsed))), *_lent_choices(then), *lend(losses))
        for network in (self.trainer.network, self._slow.network):
            network._block_learner.continues = False
        _checked(status, "every row needs an observation, an action taken, a reward and what followed, and "
                         "batches must divide the rows")
        return sum(losses) / len(losses)

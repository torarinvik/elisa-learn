"""Learning how reward to come is spread out, and choosing by as much of that as is wanted."""

from __future__ import annotations

from array import array
from operator import index
from random import Random
from typing import TYPE_CHECKING, Final

from .._callers import refuse_own
from .._credit import RowTrainer, SlowCopy
from .._credit._buffers import flat, frames_view, zeros
from .._credit._signal_trainer import named_pace
from .._layers import _cpu_backend
from ._critics import unit_interval

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import SupportsIndex

    from typing_extensions import Unpack

    from .._network import MultilayerGLE
    from .._types import Floats, LayerModel, LayerRecord, LentRecord, Numbers, RowOptions


_NOTHING: Final = array("f")
_NONE: Final = array("I")
_NONFINITE = 2


def _choices(values: Iterable[int] | None) -> array[int]:
    if values is None:
        return _NONE
    return values if type(values) is array and values.typecode == "I" else array("I", values)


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
        self._aims: LentRecord = {"actions": self.actions, "discount": unit_interval(gamma, "gamma"), "knee": float(knee),
                      "pace": self._slow.rate, "weights": zeros(self.quantile_count), "threads": self.trainer._threads}
        # The random numbers of Random(seed), which the library draws from here.
        self._draws = array("d", (*Random(seed).getstate()[1], 0.0, 0.0))
        self.outcomes = outcomes

    @property
    def outcomes(self) -> tuple[float, float]:
        """Which outcomes count, as a range from the worst, zero, to the best, one."""
        return self._outcomes

    @outcomes.setter
    def outcomes(self, outcomes: tuple[float, float]) -> None:
        low, high = map(float, outcomes)
        if not _cpu_backend().weigh_outcomes(low, high, self._aims["weights"]):
            raise ValueError("outcomes must be a range within zero and one")
        self._outcomes = low, high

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

    @staticmethod
    def _lent(network: MultilayerGLE) -> tuple[list[LayerRecord], list[LayerModel], array[int]]:
        """The network's buffers, and how many steps it and Adam have taken."""
        return *network._cpu_bindings(1.0), array("Q", (network._steps, network._adam_steps))

    @staticmethod
    def _ran(network: MultilayerGLE, taken: array[int]) -> None:
        network._steps, network._adam_steps = taken
        network._block_learner.continues = False

    def values(self, observations: Numbers) -> memoryview[float]:
        """What each action is worth by the outcomes that count: an array of shape (rows, actions)."""
        seen, rows = self._rows(observations, "observations")
        network, values = self.trainer.network, zeros(rows * self.actions)
        lent = self._lent(network)
        if not _cpu_backend().quantile_values(*lent, self._aims, seen, values):
            raise ValueError("inputs must match the network's dimensions")
        self._ran(network, lent[-1])
        return frames_view(values, (rows, self.actions))

    def choose(self, observations: Numbers, *, explore: float = 0.0) -> array[int]:
        """The best action for each row of observations, or any at all with the probability `explore`."""
        seen, rows = self._rows(observations, "observations")
        network, chosen = self.trainer.network, array("I", bytes(4 * rows))
        lent = self._lent(network)
        if not _cpu_backend().quantile_choose(*lent, self._aims, seen, explore, self._draws, chosen):
            raise ValueError("inputs must match the network's dimensions")
        self._ran(network, lent[-1])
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
        trainer = self._plain_trainer()
        network, slow = trainer.network, self._slow.network
        happened: LentRecord = {"observations": self._rows(observations, "observations")[0], "taken": _choices(taken),
                    "rewards": flat(rewards, "rewards"), "following": self._rows(following, "following")[0],
                    "ended": _choices(ended), "elapsed": _NOTHING if elapsed is None else array("f", elapsed),
                    "next": _choices(then)}
        pace = named_pace(*trainer._pace(eta))
        if trainer._gradients is None:
            trainer._gradients = zeros(sum((layer.inputs + 1) * layer.outputs for layer in network._layers))
        descent: LentRecord = {"pace": pace, "decays": trainer._trace_decays if trainer._credit == "traces" else _NOTHING,
                   "gradients": trainer._gradients}
        own, copy, losses = self._lent(network), self._lent(slow), array("d", bytes(8 * max(index(batches), 0)))
        status = _cpu_backend().quantile_learn(*own, *copy, self._aims, descent, happened, losses)
        self._ran(network, own[-1])
        self._ran(slow, copy[-1])
        if status:
            raise ValueError("the quantiles are no longer numbers" if status == _NONFINITE else
                             "every row needs an observation, an action taken, a reward and what followed, and "
                             "batches must divide the rows")
        return sum(losses) / len(losses)

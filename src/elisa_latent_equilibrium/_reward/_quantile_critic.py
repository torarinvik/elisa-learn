"""Learning how reward to come is spread out, and choosing by as much of that as is wanted."""

from __future__ import annotations

from array import array
from math import isnan
from random import Random

from .._credit import RowTrainer, SlowCopy
from .._credit._buffers import flat, frames_view, zeros
from .._layers import _cpu_backend
from ._critics import unit_interval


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

    def __init__(self, network, *, actions=1, gamma=0.99, outcomes=(0.0, 1.0), slow_rate=0.01, knee=1.0, seed=0,
                 **options):
        self.trainer = RowTrainer(network, **options)
        width = network._layers[-1].outputs
        self.actions = int(actions)
        if self.actions < 1 or width % self.actions:
            raise ValueError("the last layer must have as many quantiles for each action")
        self.quantile_count = width // self.actions
        self._gamma, self._knee = unit_interval(gamma, "gamma"), float(knee)
        self._slow = SlowCopy(network, rate=slow_rate)
        self._slow_trainer = RowTrainer(self._slow.network)
        self._random, self.outcomes = Random(seed), outcomes

    @property
    def outcomes(self):
        """Which outcomes count, as a range from the worst, zero, to the best, one."""
        return self._outcomes

    @outcomes.setter
    def outcomes(self, outcomes):
        low, high = map(float, outcomes)
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("outcomes must be a range within zero and one")
        self._outcomes, count = (low, high), self.quantile_count
        self._weights = array("f", (max(0.0, min(high, (place + 1) / count) - max(low, place / count)) / (high - low)
                                    for place in range(count)))

    def quantiles(self, observations):
        """How reward may turn out: an array of shape (rows, actions, quantiles)."""
        found = self.trainer.rows(flat(observations, "observations"))
        return frames_view(found, (len(found) // (self.actions * self.quantile_count), self.actions,
                                   self.quantile_count))

    def values(self, observations):
        """What each action is worth by the outcomes that count: an array of shape (rows, actions)."""
        values = self._worth(self.trainer.rows(flat(observations, "observations")))
        return frames_view(values, (len(values) // self.actions, self.actions))

    def _worth(self, quantiles):
        values = zeros(len(quantiles) // self.quantile_count)
        _cpu_backend().weigh_quantiles(quantiles, self._weights, values)
        return values

    def _best(self, values):
        chosen = array("I", bytes(4 * (len(values) // self.actions)))
        _cpu_backend().best_options(values, chosen)
        return chosen

    def choose(self, observations, *, explore=0.0):
        """The best action for each row of observations, or any at all with the probability `explore`."""
        chosen = self._best(self._worth(self.trainer.rows(flat(observations, "observations"))))
        if explore:
            for row in range(len(chosen)):
                if self._random.random() < explore:
                    chosen[row] = self._random.randrange(self.actions)
        return chosen

    def learn(self, eta, observations, taken, rewards, following, *, ended=None, elapsed=None, then=None):
        """Learn from transitions, and return how far off the quantiles were.

        Each row has an observation, the action taken, the reward and the
        observation that followed. ended marks the rows that nothing
        followed, elapsed gives how many discounted steps each took, and
        `then` the action taken next where that was not the best one.
        """
        backend, following = _cpu_backend(), flat(following, "following")
        taken = taken if type(taken) is array and taken.typecode == "I" else array("I", taken)
        if then is None:
            then = self._best(self._worth(self.trainer.rows(following)))
        gains = dict(rewards=flat(rewards, "rewards"), ended=array("I", ended or ()), elapsed=array("f", elapsed or ()),
                     gamma=self._gamma)
        targets = zeros(len(taken) * self.quantile_count)
        loss = float("nan")
        if backend.look_ahead(self._slow_trainer.rows(following), array("I", then), gains, targets):
            found = self.trainer.rows(flat(observations, "observations"))
            loss = backend.teach_quantiles(found, taken, self.quantile_count, targets, self._knee, 1.0,
                                           self.trainer.signals)
        if isnan(loss):
            raise ValueError("every row needs an observation, an action taken, a reward and what followed")
        self.trainer.backward()
        self.trainer.step(eta)
        self._slow.follow()
        return loss

"""What networks of experts do, written out for one expert after another, to compare them with.

Every expert is a `RowTrainer` of its own here, or another `ReferenceExperts`. What one row
asks of its experts comes from the small functions that the library has for it.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from functools import reduce
from math import sqrt
from operator import add
from random import Random
from typing import TYPE_CHECKING, Any, NamedTuple, Union

from elisa_learn import RowTrainer, _cpu
from elisa_learn.plasticity import resized

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from elisa_learn import MultilayerGLE

    Expert = Union[RowTrainer, "ReferenceExperts"]


def zeros(count: int) -> array[float]:
    return array("f", bytes(4 * count))


@dataclass
class Choice:
    """Which experts answer each row, best first, and how much each of them counts there.

    `places` lists where among `chosen` every expert is, one after another as `starts` divides them.
    """

    chosen: array[int]
    shares: array[float]
    kept: int
    places: array[int]
    starts: array[int]


@dataclass
class Lesson:
    """What the router learns by from rewards."""

    awake: array[int]
    costs: array[float]
    baseline: float
    entropy: float


@dataclass
class Takings:
    """How much of the rows each expert got, and what it missed by there."""

    rows: array[float]
    misses: array[float]


class Part(NamedTuple):
    """The places among all choices that one expert answered, and what it said there."""

    expert: Expert
    places: array[int]
    answers: array[float]


class ReferenceExperts:
    """An `ExpertNetwork` that runs one network at a time.

    The weights that it learns are the same to the bit where the experts were made for batches of one row.
    """

    def __init__(self, experts: Sequence[MultilayerGLE | ReferenceExperts], router: MultilayerGLE, *, keep: int = 1, price: float = 0.0,
                 costs: Sequence[float] | None = None, entropy: float = 0.0, seed: int = 0, **options: Any) -> None:
        self.experts: list[Expert] = [expert if isinstance(expert, ReferenceExperts) else RowTrainer(expert, **options)
                                      for expert in experts]
        self.router = RowTrainer(router, **options)
        self.keep, self.usage = keep, [0] * len(self.experts)
        self._inputs, self._outputs = self.router._inputs, self.experts[0]._outputs
        self._price, self._costs, self._entropy, self._seed = price, None if costs is None else list(costs), entropy, seed
        self._awake = [1] * len(self.experts)
        self._draws = self._lessons = 0
        self._baseline = 0.0
        self._waiting: set[int] = set()
        self._router_waits = False

    @property
    def work(self) -> float:
        return self.router.work + self.keep * reduce(add, (expert.work for expert in self.experts)) / len(self.experts)

    def networks(self) -> Iterator[MultilayerGLE]:
        """The router, and then every expert or the networks in it."""
        yield self.router.network
        for expert in self.experts:
            if isinstance(expert, ReferenceExperts):
                yield from expert.networks()
            else:
                yield expert.network

    # Which experts there are.

    def sleep(self, expert: int) -> None:
        self._awake[expert] = 0

    def wake(self, expert: int) -> None:
        self._awake[expert] = 1

    def split(self, expert: int, *, nudge: float, seed: int) -> None:
        source, random = self.experts[expert], Random(seed)
        assert isinstance(source, RowTrainer)
        network = source.network.copy()
        for layer in network.layers:
            size = nudge * sqrt(sum(weight * weight for weight in layer.weights) / len(layer.weights))
            layer.weights[:] = array("f", (weight + random.gauss(0, 1) * size for weight in layer.weights))
        self._regroup([*range(len(self.experts)), expert])
        self.experts[-1], self.usage[-1], self._awake[-1] = source.on(network), 0, 1

    def remove(self, expert: int) -> None:
        self._regroup([place for place in range(len(self.experts)) if place != expert])

    def _regroup(self, members: Sequence[int]) -> None:
        self.router = self.router.on(resized(self.router.network, -1, members))
        self.experts = [self.experts[member] for member in members]
        self.usage, self._awake = [self.usage[member] for member in members], [self._awake[member] for member in members]
        if self._costs is not None:
            self._costs = [self._costs[member] for member in members]

    # Answering and learning.

    @property
    def chosen(self) -> list[list[int]]:
        chosen = self._choice.chosen.tolist()
        return [chosen[start:start + self.keep] for start in range(0, len(chosen), self.keep)]

    def rows(self, inputs: array[float], *, explore: bool = False) -> array[float]:
        scores, count = array("f", self.router.rows(inputs)), len(self.experts)
        rows = len(scores) // count
        size = rows * self.keep
        choice = Choice(array("I", bytes(4 * size)), zeros(size), self.keep, array("I", bytes(4 * size)), array("I", bytes(4 * (count + 1))))
        if not _cpu.choose_experts(scores, array("I", self._awake), choice, explore, self._seed, self._draws):
            raise ValueError("too few experts are awake")
        self._draws, self._over = self._draws + 1, float(rows)
        self._ran: dict[int, Part] = {}
        answers = zeros(rows * self._outputs)
        for number, expert in enumerate(self.experts):
            places = choice.places[choice.starts[number]:choice.starts[number + 1]]
            if places:
                self.usage[number] += len(places)
                own = zeros(len(places) * self._inputs)
                assert _cpu.gather_rows(inputs, places, self.keep, own)
                said = array("f", expert.rows(own, explore=explore) if isinstance(expert, ReferenceExperts) else expert.rows(own))
                assert _cpu.put_back_rows(said, places, self.keep, choice.shares, answers)
                self._ran[number] = Part(expert, places, said)
        self._scores, self._choice = scores, choice
        return answers

    def backward(self, signals: array[float], *, input_signals: bool = False, over: float | None = None) -> array[float] | None:
        rows, shares = len(signals) // self._outputs, self._choice.shares
        self._over = rows if over is None else over
        below, worth = zeros(rows * self._inputs), zeros(len(shares))
        for number, (expert, places, answers) in self._ran.items():
            own = zeros(len(answers))
            assert _cpu.credit_expert(signals, answers, places, shares, self.keep, own, worth)
            asked = expert.backward(own, input_signals=input_signals, over=self._over)
            if asked is not None:
                assert _cpu.put_back_rows(asked, places, self.keep, array("f"), below)
            self._waiting.add(number)
        if self.keep > 1:
            wanted = zeros(len(self._scores))
            assert _cpu.credit_shares(self._choice, worth, wanted, len(self.experts))
            asked = self._teach_router(wanted, input_signals)
            if asked is not None:
                below = array("f", map(add, below, asked))
        return below if input_signals else None

    def _teach_router(self, wanted: array[float], input_signals: bool = False) -> array[float] | None:
        self._router_waits = True
        return self.router.backward(wanted, input_signals=input_signals, over=self._over)

    def reward(self, rewards: array[float]) -> float:
        costs = self._costs
        if costs is None:
            works = [expert.work for expert in self.experts]
            costs = [work / max(works) for work in works]
        lesson = Lesson(array("I", self._awake), array("f", (self._price * cost for cost in costs)), self._baseline, self._entropy)
        wanted = zeros(len(self._scores))
        earned = _cpu.credit_rewards(self._scores, self._choice, rewards, lesson, wanted)
        self._lessons += 1
        self._baseline += max(1 / self._lessons, 0.05) * (earned - self._baseline)
        self._teach_router(wanted)
        for number, (expert, places, _) in self._ran.items():
            if isinstance(expert, ReferenceExperts):
                own = zeros(len(places))
                assert _cpu.gather_rows(rewards, places, self.keep, own)
                expert.reward(own)
                self._waiting.add(number)
        return earned

    def step(self, eta: float) -> None:
        if self._router_waits:
            self.router.step(eta)
        for number in sorted(self._waiting):
            self.experts[number].step(eta)
        self._router_waits = False
        self._waiting.clear()

    def learn(self, eta: float, signals: array[float], *, rewards: array[float] | None = None) -> None:
        self.backward(signals)
        if rewards is not None:
            self.reward(rewards)
        self.step(eta)

    def compete(self, eta: float, inputs: array[float], targets: array[float], *, candidates: int, spread: float) -> tuple[float, Takings]:
        """Let `candidates` experts compete for every row, and return the loss, and what each got of the rows and missed by."""
        kept, self.keep = self.keep, candidates
        self.rows(inputs, explore=candidates < len(self.experts))
        misses, own = zeros(len(self._choice.shares)), {number: zeros(len(part.answers)) for number, part in self._ran.items()}
        for number, part in self._ran.items():
            assert _cpu.miss_targets(part.answers, targets, part.places, candidates, own[number], misses)
        spread = spread or 2.0 * max(reduce(add, misses) / len(misses), 1e-12) / self._outputs
        takings = Takings(zeros(len(self.experts)), zeros(len(self.experts)))
        wanted = zeros(len(self._scores))
        loss = _cpu.settle_rivals(self._choice, misses, spread, wanted, takings)
        for number, part in self._ran.items():
            assert _cpu.share_out(own[number], part.places, self._choice.shares)
            part.expert.backward(own[number], over=self._over)
            self._waiting.add(number)
        self._teach_router(wanted)
        self.step(eta)
        self.keep = kept
        return loss, takings

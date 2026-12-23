"""Networks of experts against `ReferenceExperts`, which runs one network at a time, through random histories."""

from __future__ import annotations

from array import array
from ctypes import c_double, c_uint64
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import MultilayerGLE
from elisa_learn._library_calls import lend, quick
from elisa_learn.experts import ExpertNetwork, PackedTrainingRoutes, RouteFlags, SpecialisingExperts
from elisa_learn.objectives import SquaredError

from .reference import ReferenceExperts, zeros

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from elisa_learn._types import Floats

ETA = 0.02
DESCENTS: tuple[dict[str, Any], ...] = ({}, {"momentum": 0.8}, {"momentum": 0.6, "nesterov": True}, {"optimizer": "adam"},
                                        {"optimizer": "adam", "betas": (0.8, 0.95), "epsilon": 1e-6, "weight_decay": 0.03})
KINDS = ("tanh", "relu", "logistic", "elu", "softplus", "linear")
# Where the library keeps how far apart misses are, and what its advice means.
SPREAD, REMOVE, SPLIT = 6, 2, 3


def networks(experts: ExpertNetwork) -> Iterator[MultilayerGLE]:
    """The router, and then every expert or the networks in it, as `ReferenceExperts` lists them."""
    yield experts.router.network
    for expert in experts.experts:
        if isinstance(expert, ExpertNetwork):
            yield from networks(expert)
        else:
            yield expert.network


def learned(models: Iterable[MultilayerGLE]) -> list[Any]:
    """All that descent has changed. A network without a moment is as one where it is nought."""
    return [[(list(layer.weights), list(layer.bias), *(list(moment) or [0.0] * (len(layer.weights) + len(layer.bias))
                                                       for moment in (layer.velocity, layer.second_moment)))
             for layer in model.layers] + [model._adam_steps] for model in models]


def slowly(own: Callable[[array[float]], Floats], objective: SquaredError, team: ReferenceExperts, inputs: array[float],
           targets: array[float]) -> float:
    """One lesson of a fit, from rows that `own` answers."""
    answers = memoryview(array("f", own(inputs)))
    signals = zeros(len(answers))
    shape = 1, len(answers) // team._outputs, team._outputs
    loss = objective.add(answers.cast("B").cast("f", shape), signals, targets=targets)
    team.learn(ETA, signals)
    return loss


class History:
    """The same calls to an `ExpertNetwork` and to its reference, one after another, drawn at random."""

    def __init__(self, test: unittest.TestCase, seed: int, *, nested: bool) -> None:
        self.test, self.draw = test, Random(seed)
        self.inputs, self.outputs = self.draw.randrange(1, 5), self.draw.randrange(1, 4)
        self.options = self.draw.choice(DESCENTS)
        self.team, self.slow = self.build(2 if nested else 0)

    def noise(self, count: int) -> array[float]:
        return array("f", (self.draw.gauss(0, 1) for _ in range(count)))

    def pair(self, batch: int, *widths: int, last: str = "linear") -> tuple[MultilayerGLE, MultilayerGLE]:
        network = MultilayerGLE.from_widths(batch, widths, activation=self.draw.choice(KINDS), output_activation=last,
                                            seed=self.draw.randrange(1000))
        if self.draw.random() < 0.2:
            network.layers[0].eta_scale = 0.5
        if self.draw.random() < 0.2:
            network.layers[-1].plasticity = array("f", (self.draw.random() for _ in range((widths[-2] + 1) * widths[-1])))
        return network, network.copy()

    def build(self, depth: int) -> tuple[ExpertNetwork, ReferenceExperts]:
        draw, count = self.draw, self.draw.randrange(1, 6)
        shared = [draw.randrange(1, 6)] * draw.randrange(0, 3) if draw.random() < 0.5 else None
        members: list[tuple[Any, Any]] = []
        for place in range(count):
            if depth and (place == 0 or draw.random() < 0.3):
                members.append(self.build(depth - 1))
            else:
                hidden = [draw.randrange(1, 6) for _ in range(draw.randrange(0, 3))] if shared is None else shared
                members.append(self.pair(1, self.inputs, *hidden, self.outputs, last=draw.choice(("linear", "tanh", "softmax"))))
        router, other = self.pair(draw.choice((1, 3, 8)), self.inputs, 4, count)
        aims: dict[str, Any] = {"keep": draw.randrange(1, count + 1), "price": draw.choice((0.0, 0.1)), "entropy": draw.choice((0.0, 0.1)),
                                "seed": draw.randrange(1 << 32), **self.options}
        if draw.random() < 0.3:
            aims["costs"] = [draw.random() for _ in range(count)]
        return (ExpertNetwork([own for own, _ in members], router, threads=1, **aims),
                ReferenceExperts([own for _, own in members], other, **aims))

    def assert_alike(self) -> None:
        self.test.assertEqual(self.team.usage, self.slow.usage)
        self.test.assertEqual(learned(networks(self.team)), learned(self.slow.networks()))

    def answer(self) -> int:
        rows, explore = self.draw.choice((1, 2, 5, 8, 13)), self.draw.random() < 0.5
        inputs = self.noise(rows * self.inputs)
        self.test.assertEqual(list(self.team.rows(inputs, explore=explore)), list(self.slow.rows(inputs, explore=explore)))
        self.test.assertEqual(self.team.chosen, self.slow.chosen)
        return rows

    def credit(self, rows: int) -> None:
        """Signals and perhaps rewards for the latest answer.

        The reference has what is asked of the inputs from trainers that multiply it by a share and divide it again.
        """
        signals, below, over = self.noise(rows * self.outputs), self.draw.random() < 0.5, self.draw.choice((None, 2.0, 7.5))
        asked = self.team.backward(signals, input_signals=below, over=over)
        wanted = self.slow.backward(signals, input_signals=below, over=over)
        self.test.assertEqual((asked is None, wanted is None), (not below, not below))
        for own, other in zip(asked or (), wanted or ()):
            self.test.assertAlmostEqual(own, other, delta=1e-6 * max(1.0, abs(other)))
        if self.draw.random() < 0.5:
            rewards = self.noise(rows)
            self.test.assertEqual(self.team.reward(rewards), self.slow.reward(rewards))

    def lesson(self) -> None:
        """One step from the gradients of one to three batches, and perhaps an answer that nothing is learned from."""
        for _ in range(self.draw.choice((1, 1, 2, 3))):
            self.credit(self.answer())
        if self.draw.random() < 0.3:
            self.answer()
        for team in (self.team, self.slow):
            team.step(ETA)

    def follow_routes(self) -> None:
        """Many batches whose signals are known beforehand, in one call."""
        draw, rows, catalogue, routes = self.draw, self.draw.choice((1, 3, 8)), self.draw.randrange(1, 4), self.draw.randrange(1, 7)
        inputs, signals = self.noise(catalogue * rows * self.inputs), self.noise(catalogue * rows * self.outputs)
        flags = [RouteFlags(draw.randrange(8)) for _ in range(routes - 1)] + [RouteFlags.UPDATE | draw.choice((0, RouteFlags.EXPLORE))]
        batches = [draw.randrange(catalogue) for _ in flags]
        rates = [draw.choice((0.01, 0.02)) for flag in flags if flag & RouteFlags.UPDATE]
        found = self.team.train_routes(PackedTrainingRoutes(inputs, signals, batches, batch_size=rows, flags=flags, rates=rates))
        answers, asked, pace = array("f"), array("f"), iter(rates)
        for batch, flag in zip(batches, flags):
            answers.extend(self.slow.rows(inputs[batch * rows * self.inputs:(batch + 1) * rows * self.inputs],
                                          explore=bool(flag & RouteFlags.EXPLORE)))
            below = self.slow.backward(signals[batch * rows * self.outputs:(batch + 1) * rows * self.outputs],
                                       input_signals=bool(flag & RouteFlags.INPUT_SIGNALS))
            asked.extend(below or ())
            if flag & RouteFlags.UPDATE:
                self.slow.step(next(pace))
        self.test.assertEqual(found.answers, answers)
        for own, other in zip(found.input_signals or (), asked):
            self.test.assertAlmostEqual(own, other, delta=1e-6 * max(1.0, abs(other)))

    def fit(self) -> None:
        batch, batches = self.draw.choice((1, 3, 8)), self.draw.randrange(1, 4)
        inputs, targets = self.noise(batch * batches * self.inputs), self.noise(batch * batches * self.outputs)
        losses, objective = self.team.fit(inputs, targets, SquaredError(), eta=ETA, epochs=2, batch=batch, shuffled=False), SquaredError()
        for loss in losses:
            each = [slowly(self.slow.rows, objective, self.slow, inputs[first * self.inputs:(first + batch) * self.inputs],
                           targets[first * self.outputs:(first + batch) * self.outputs]) for first in range(0, batch * batches, batch)]
            self.test.assertAlmostEqual(loss, sum(each) / batches, places=5)

    def change(self) -> None:
        """Another set of experts."""
        draw, count = self.draw, len(self.team.experts)
        kind, expert = draw.choice(("sleep", "wake", "split", "remove")), draw.randrange(count)
        idle = sum(self.slow._awake) - self.slow._awake[expert] < self.slow.keep
        if kind == "wake" or (kind in ("sleep", "remove") and not idle):
            for team in (self.team, self.slow):
                getattr(team, kind)(expert)
        elif kind == "split" and not isinstance(self.team.experts[expert], ExpertNetwork):
            seed = draw.randrange(1 << 64)
            self.test.assertEqual(self.team.split(expert, nudge=0.1, seed=seed), count)
            self.slow.split(expert, nudge=0.1, seed=seed)


class ReferenceTest(unittest.TestCase):
    def test_what_experts_learn(self) -> None:
        for seed in range(60):
            with self.subTest(seed=seed):
                history = History(self, seed, nested=False)
                for _ in range(8):
                    history.draw.choice((history.lesson, history.lesson, history.follow_routes, history.fit, history.change))()
                    history.assert_alike()

    def test_what_experts_that_are_teams_learn(self) -> None:
        for seed in range(60):
            with self.subTest(seed=seed):
                history = History(self, seed, nested=True)
                for _ in range(8):
                    history.draw.choice((history.lesson, history.lesson, history.change))()
                    history.assert_alike()

    def test_what_experts_that_compete_learn(self) -> None:
        sizes = set()
        for seed in range(30):
            with self.subTest(seed=seed):
                history = History(self, seed, nested=False)
                team, slow, draw = history.team, history.slow, history.draw
                wanted, first = draw.choice((None, 1, 2)), draw.randrange(100)
                learner = SpecialisingExperts(team, candidates=wanted, most=6, settle=4, gain=0.2, idle=0.1, nudge=0.2, seed=first)
                state = learner._state[:]
                for _ in range(30):
                    rows, count = draw.choice((1, 5, 8)), len(slow.experts)
                    inputs, targets = history.noise(rows * history.inputs), history.noise(rows * history.outputs)
                    loss, takings = slow.compete(ETA, inputs, targets, candidates=min(wanted or count, count), spread=state[SPREAD])
                    self.assertEqual(learner.learn(ETA, inputs, targets), loss)
                    advice = array("I", (0, 0))
                    self.assertEqual(quick("specialists_follow")(*lend(state), *lend(takings.rows), *lend(takings.misses), c_uint64(rows),
                                                                 c_uint64(history.outputs), c_double(loss), *lend(advice)), 0)
                    if advice[0] == REMOVE:
                        slow.remove(advice[1])
                    elif advice[0] == SPLIT:
                        first += 1
                        slow.split(advice[1], nudge=0.2, seed=first)
                    if advice[0]:
                        self.assertEqual(quick("specialists_restart")(*lend(state), c_uint64(len(slow.experts))), 0)
                    sizes.add(len(slow.experts))
                    self.assertEqual(learner._state, state)
                    history.assert_alike()
        self.assertGreater(len(sizes), 3)


if __name__ == "__main__":
    unittest.main()

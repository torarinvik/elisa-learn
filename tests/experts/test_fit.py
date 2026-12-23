"""Expert networks that learn from many examples in one call, against the same lessons one by one."""

from __future__ import annotations

import signal
import threading
import unittest
from array import array
from random import Random
from typing import Any

from elisa_learn import MultilayerGLE
from elisa_learn.experts import ExpertNetwork, SpecialisingExperts
from elisa_learn.objectives import SquaredError

INPUTS, OUTPUTS, EXPERTS, ROWS = 3, 2, 3, 4
KEPT = ("weights", "bias", "velocity", "second_moment")


class FitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.draw = Random(4)

    def normal(self, count: int) -> array[float]:
        return array("f", (self.draw.gauss(0, 1) for _ in range(count)))

    @staticmethod
    def team(batch: int = ROWS, **settings: Any) -> ExpertNetwork:
        shapes = ((INPUTS, 5, OUTPUTS), (INPUTS, OUTPUTS), (INPUTS, 3, 4, OUTPUTS))
        return ExpertNetwork([MultilayerGLE.from_widths(batch, widths, seed=place) for place, widths in enumerate(shapes)],
                             MultilayerGLE.from_widths(batch, (INPUTS, EXPERTS), seed=9), price=0.1, seed=3, **settings)

    @staticmethod
    def state(team: ExpertNetwork) -> tuple[Any, ...]:
        networks = [team.router.network, *(expert.network for expert in team.experts)]
        return ([[list(getattr(layer, name)) for layer in network.layers for name in KEPT] for network in networks],
                [(network._steps, network._adam_steps) for network in networks], list(team.usage), team._step, list(team._memory))

    def lesson(self, team: ExpertNetwork, inputs: array[float], targets: array[float], explore: bool) -> None:
        answers = team.rows(inputs, explore=explore)
        signals = array("f", (wanted - answer for wanted, answer in zip(targets, answers)))
        rewards = [-sum(signal * signal for signal in signals[row:row + OUTPUTS]) / 2 for row in range(0, len(signals), OUTPUTS)]
        team.learn(0.05, signals, rewards=array("f", rewards) if explore else None)

    def test_a_fit_is_what_its_lessons_would_be(self) -> None:
        inputs, targets = self.normal(2 * ROWS * INPUTS), self.normal(2 * ROWS * OUTPUTS)
        cases: list[dict[str, Any]] = [{}, {"momentum": 0.5}, {"optimizer": "adam", "weight_decay": 0.01}]
        settings: dict[str, Any]
        for settings in cases:
            for keep, explore in ((1, False), (1, True), (2, True)):
                with self.subTest(settings=settings, keep=keep, explore=explore):
                    fitted, taught = self.team(keep=keep, **settings), self.team(keep=keep, **settings)
                    for team in (fitted, taught):
                        self.lesson(team, inputs[:2 * INPUTS], targets[:2 * OUTPUTS], True)
                        team.sleep(1)
                    losses = fitted.fit(inputs, targets, SquaredError(), eta=0.05, epochs=3, batch=ROWS, explore=explore,
                                        shuffled=False)
                    for _ in range(3):
                        for first in (0, ROWS):
                            self.lesson(taught, inputs[first * INPUTS:(first + ROWS) * INPUTS],
                                        targets[first * OUTPUTS:(first + ROWS) * OUTPUTS], explore)
                    self.assertEqual(len(losses), 3)
                    # The rewards here are sums of doubles, so what the router learns from them may differ in the last digit.
                    self.assert_close(self.state(fitted), self.state(taught))

    def assert_close(self, found: Any, wanted: Any) -> None:  # noqa: ANN401 - numbers, or lists of them
        if isinstance(found, float):
            self.assertAlmostEqual(found, wanted, places=5)
        elif isinstance(found, int):
            self.assertEqual(found, wanted)
        else:
            self.assertEqual(len(found), len(wanted))
            for one, other in zip(found, wanted):
                self.assert_close(one, other)

    def test_momentum_carries_over_between_batches_of_other_sizes(self) -> None:
        inputs, targets = self.normal(ROWS * INPUTS), self.normal(ROWS * OUTPUTS)
        fitted, taught = (self.team(batch=2, keep=2, momentum=0.5) for _ in range(2))
        for _ in range(3):
            fitted.fit(inputs, targets, SquaredError(), eta=0.05, batch=ROWS, shuffled=False)
            self.lesson(taught, inputs, targets, False)
            for team in (fitted, taught):
                self.lesson(team, inputs[:INPUTS], targets[:OUTPUTS], False)
        self.assert_close(self.state(fitted), self.state(taught))

    def test_experts_compete_for_many_examples_as_they_do_for_a_few(self) -> None:
        inputs, targets = self.normal(2 * ROWS * INPUTS), self.normal(2 * ROWS * OUTPUTS)
        for candidates in (None, 1):
            with self.subTest(candidates=candidates):
                fitted, taught = (SpecialisingExperts(self.team(optimizer="adam"), candidates=candidates, most=5, settle=4)
                                  for _ in range(2))
                shares = fitted.shares
                losses = fitted.fit(inputs, targets, eta=0.02, epochs=40, batch=ROWS, shuffled=False)
                for epoch in range(40):
                    lessons = [taught.learn(0.02, inputs[first * INPUTS:(first + ROWS) * INPUTS],
                                            targets[first * OUTPUTS:(first + ROWS) * OUTPUTS]) for first in (0, ROWS)]
                    self.assertAlmostEqual(losses[epoch], sum(lessons) / 2)
                self.assertNotEqual(len(fitted.experts.experts), EXPERTS)
                self.assertEqual(self.state(fitted.experts), self.state(taught.experts))
                self.assertEqual((fitted.shares, fitted.errors), (taught.shares, taught.errors))
                self.assertIsNot(fitted.shares, shares)
        with self.assertRaises(ValueError):
            fitted.fit(inputs, targets[:-1], eta=0.02)
        with self.assertRaises(ValueError):
            fitted.fit(inputs, targets, eta=0.02, epochs=0)

    def test_it_learns_who_is_good_at_what(self) -> None:
        inputs = self.normal(256 * INPUTS)
        targets = array("f", (value for row in range(256) for value in (
            abs(inputs[row * INPUTS]), inputs[row * INPUTS + 1] if inputs[row * INPUTS] > 0 else -inputs[row * INPUTS + 1])))
        losses = self.team(keep=2, optimizer="adam").fit(inputs, targets, SquaredError(), eta=0.01, epochs=150, explore=True)
        self.assertLess(losses[-1], losses[0] / 5)

    def test_refusals_leave_everything_as_it_was(self) -> None:
        inputs, targets = self.normal(8 * INPUTS), self.normal(8 * OUTPUTS)
        team = self.team(optimizer="adam")
        before = self.state(team)
        wrong: list[tuple[array, array, dict[str, Any]]] = [
            (inputs[:-1], targets, {}), (inputs, targets[:-1], {}), (inputs, targets, {"epochs": 0}), (inputs, targets, {"batch": 0}),
            (inputs, targets, {"patience": 0}), (inputs, targets, {"eta": float("nan")})]
        for seen, aims, settings in wrong:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                team.fit(seen, aims, SquaredError(), **{"eta": 0.1, **settings})
        self.assertEqual(self.state(team), before)
        nested = ExpertNetwork([self.team()], MultilayerGLE.from_widths(ROWS, (INPUTS, 1), seed=1))
        with self.assertRaisesRegex(ValueError, "not mixtures"):
            nested.fit(inputs, targets, SquaredError(), eta=0.1)
        shared = MultilayerGLE.from_widths(ROWS, (INPUTS, OUTPUTS), seed=1)
        twice = ExpertNetwork([shared, shared], MultilayerGLE.from_widths(ROWS, (INPUTS, 2), seed=1))
        with self.assertRaisesRegex(ValueError, "of their own"):
            twice.fit(inputs, targets, SquaredError(), eta=0.1)
        team.rows(inputs)
        team.backward(targets)
        with self.assertRaisesRegex(RuntimeError, "step"):
            team.fit(inputs, targets, SquaredError(), eta=0.1)

    @unittest.skipUnless(hasattr(signal, "pthread_kill"), "needs signals for one thread")
    def test_a_signal_ends_it_and_keeps_what_was_learned(self) -> None:
        inputs, targets = self.normal(64 * INPUTS), self.normal(64 * OUTPUTS)
        team = self.team(optimizer="adam")
        timer = threading.Timer(0.1, signal.pthread_kill, (threading.main_thread().ident, signal.SIGINT))
        timer.start()
        with self.assertRaises(KeyboardInterrupt):
            team.fit(inputs, targets, SquaredError(), eta=0.001, epochs=10**6)
        self.assertGreater(team._step, 0)
        self.assertLess(team._step, 2 * 10**6)
        self.assertEqual(sum(team.usage), team._step * 32)
        self.assertEqual(team.router.network._steps, team._step)


if __name__ == "__main__":
    unittest.main()

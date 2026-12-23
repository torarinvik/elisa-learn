"""Batches with known signals, which one call trains a network of experts on. `test_reference` checks what they teach."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn.experts import ExpertNetwork, PackedTrainingRoutes, RouteFlags, TrainingRoute

from .test_network import INPUTS, OUTPUTS, ROWS, learned, network, noise, team

if TYPE_CHECKING:
    from collections.abc import Callable


def packed(count: int = 1, **settings: Any) -> PackedTrainingRoutes:
    return PackedTrainingRoutes(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, 2), [0] * count, batch_size=ROWS, **settings)


class RouteTests(unittest.TestCase):
    def refuse(self, experts: ExpertNetwork, call: Callable[[], object], says: str, kind: type[Exception] = ValueError) -> None:
        """The call is refused, and leaves the experts as they were."""
        before, usage = learned(experts), experts.usage
        with self.assertRaisesRegex(kind, says):
            call()
        self.assertEqual((learned(experts), experts.usage), (before, usage))

    def test_routes_are_what_their_batches_would_be_one_by_one(self) -> None:
        options: dict[str, Any]
        for options in ({}, {"momentum": 0.8}, {"optimizer": "adam", "threads": 2}):
            with self.subTest(options=options):
                experts, reference = team(count=16, **options), team(count=16, **options)
                for model in (experts, reference):
                    model.sleep(3)
                for rows in (8, 11):
                    routes = [TrainingRoute(noise(rows * INPUTS, i), noise(rows * OUTPUTS, i + 4), explore=bool(i % 2),
                                            update=bool(i % 2), input_signals=not i % 2) for i in range(4)]
                    results = experts.train_routes(routes, eta=0.001)
                    for route, (answers, below) in zip(routes, results):
                        self.assertEqual(list(answers), list(reference.rows(route.inputs, explore=route.explore)))
                        self.assertEqual(below, reference.backward(route.signals, input_signals=route.input_signals))
                        if route.update:
                            reference.step(0.001)
                    self.assertEqual((learned(experts), experts.usage), (learned(reference), reference.usage))
                    with self.assertRaises(RuntimeError):
                        experts.backward()

    def test_each_result_has_buffers_of_its_own(self) -> None:
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS), input_signals=True)
        (first, below), (second, _) = team().train_routes([route, TrainingRoute(route.inputs, route.signals)], eta=0.0)
        self.assertEqual(first, second)
        first[0] += 1.0
        self.assertNotEqual(first, second)
        self.assertEqual((len(below or ()), len(second)), (ROWS * INPUTS, ROWS * OUTPUTS))

    def test_flat_results_come_in_the_order_of_the_routes(self) -> None:
        experts, reference = team(), team()
        flags = [RouteFlags.INPUT_SIGNALS, 0, RouteFlags.UPDATE | RouteFlags.INPUT_SIGNALS]
        found = experts.train_routes(packed(3, flags=flags), eta=0.1)
        route = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS, 2)
        each = reference.train_routes([TrainingRoute(*route, input_signals=bool(flag & RouteFlags.INPUT_SIGNALS),
                                                     update=bool(flag & RouteFlags.UPDATE)) for flag in flags], eta=0.1)
        self.assertEqual(found.answers, array("f", (value for answers, _ in each for value in answers)))
        self.assertEqual(found.input_signals, array("f", (value for _, below in each for value in below or ())))
        self.assertIsNone(experts.train_routes(packed(), eta=0.1).input_signals)

    def test_a_schedule_that_does_not_add_up_is_refused(self) -> None:
        inputs, signals = noise(ROWS * INPUTS), noise(ROWS * OUTPUTS)
        wrong: list[tuple[dict[str, Any], str]] = [
            ({"batches": []}, "one flag per route"), ({"flags": [RouteFlags.EXPLORE]}, "end with an update"),
            ({"flags": [9]}, "unknown"), ({"batch_size": 0}, "positive"), ({"batches": [0, 0], "rates": [0.01]}, "one finite learning rate"),
            ({"batches": [0, 0], "rates": [0.01, float("nan")]}, "one finite learning rate")]
        for settings, says in wrong:
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, says):
                PackedTrainingRoutes(inputs, signals, **{"batches": [0], "batch_size": ROWS, **settings})
        for name in ("explore", "update", "input_signals"):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                TrainingRoute(inputs, signals, **{name: 1})  # type: ignore[arg-type]  # which is what is refused

    def test_refusals_leave_everything_as_it_was(self) -> None:
        experts, route = team(optimizer="adam", weight_decay=0.6), TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        experts.train_routes([route], eta=0.01)
        weights = experts.experts[0].network.layers[0].weights  # type: ignore[union-attr]  # as the experts here are networks
        rows = len(weights) // INPUTS
        for routes, eta, says in ((packed(), None, "supply eta"), (packed(rates=[0.01]), 0.01, "supply eta"),
                                  (packed(2, rates=[0.01, 2.0]), None, "settings"), ([], 0.01, "at least one route"),
                                  ([route, TrainingRoute(route.inputs, [])], 0.01, "same positive number"),
                                  ([TrainingRoute(route.inputs, route.signals, update=False)], 0.01, "end with an update"),
                                  (packed(), float("nan"), "eta"),
                                  (PackedTrainingRoutes(route.inputs, route.signals, [1], batch_size=ROWS), 0.01, "outside"),
                                  (PackedTrainingRoutes(route.inputs, route.signals[:-1], [0], batch_size=ROWS), 0.01, "same number"),
                                  ([TrainingRoute(weights, noise(rows * OUTPUTS))], 0.01, "must not lie in the weights")):
            with self.subTest(says=says):
                self.refuse(experts, lambda routes=routes, eta=eta: experts.train_routes(routes, eta=eta), says)
        nested = ExpertNetwork([experts], network(INPUTS, 1))
        self.refuse(nested, lambda: nested.train_routes([route], eta=0.01), "not mixtures")

    def test_gradients_that_wait_come_first(self) -> None:
        experts, inputs, signals = team(), noise(ROWS * INPUTS), noise(ROWS * OUTPUTS)
        experts.rows(inputs)
        experts.backward(signals)
        self.refuse(experts, lambda: experts.train_routes(packed(), eta=0.01), "step", RuntimeError)
        # The answer still stands, though the routes had more rows than it.
        experts.backward(signals)
        experts.step(0.01)
        experts.train_routes(packed(), eta=0.01)


if __name__ == "__main__":
    unittest.main()

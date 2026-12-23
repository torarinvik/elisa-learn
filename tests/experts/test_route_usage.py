"""How often routes used each expert, counted in the library and read as a live list."""

from __future__ import annotations

import unittest
from unittest.mock import patch
from array import array
from typing import Any

from elisa_learn import _cpu
from elisa_learn.experts import TrainingRoute

from .test_network import INPUTS, OUTPUTS, ROWS, noise, team
from .test_routes import single_awake_route


class RouteUsageTests(unittest.TestCase):
    def test_native_usage_accumulates_until_the_live_list_is_requested(self) -> None:
        model, route = single_awake_route()
        model.train_routes([route, route], eta=0.001)
        model.wake(1)
        model.sleep(0)
        model.train_routes([route], eta=0.001)
        self.assertEqual(model._route_usage.tolist(), [2 * ROWS, ROWS, 0])
        counts = model.usage
        counts[1] = 0
        model.train_routes([route], eta=0.001)
        self.assertIs(model.usage, counts)
        self.assertEqual(counts, [2 * ROWS, ROWS, 0])
        model.split(1)
        self.assertEqual(counts, [2 * ROWS, ROWS, 0, 0])

    def test_unobserved_usage_survives_interactive_training_and_growth(self) -> None:
        model, route = single_awake_route()
        model.train_routes([route], eta=0.001)
        model.rows(route.inputs)
        model.backward(route.signals)
        model.step(0.001)
        added = model.split(0)
        model.sleep(added)
        model.remove(1)
        model.train_routes([route], eta=0.001)
        self.assertEqual(model._route_usage.tolist(), [3 * ROWS, 0, 0])
        self.assertEqual(model.usage, [3 * ROWS, 0, 0])

    def test_usage_inspected_during_dispatch_sees_only_committed_counts(self) -> None:
        for optimizer, entry in (("sgd", "train_sgd_routes"), ("adam", "train_moment_routes")):
            model, route = single_awake_route(optimizer)
            model.train_routes([route], eta=0.001)
            train = getattr(_cpu, entry)

            def inspect(*args: Any) -> bool:
                result = train(*args)
                self.assertEqual(model.usage, [ROWS, 0, 0])
                return result

            with patch.object(_cpu, entry, side_effect=inspect):
                model.train_routes([route], eta=0.001)
            self.assertEqual(model.usage, [2 * ROWS, 0, 0])

    def test_native_usage_can_fill_the_last_slot_and_skip_saturated_sleepers(self) -> None:
        model = team(keep=2)
        model.sleep(2)
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))
        maximum = (1 << 64) - 1
        train = _cpu.train_sgd_routes

        def near_limit(*args: Any) -> bool:
            usage = args[7]["usage"]
            usage[:] = array("Q", [maximum - ROWS, maximum - ROWS, maximum])
            self.assertTrue(train(*args))
            self.assertEqual(list(usage), [maximum] * 3)
            return True

        with patch.object(_cpu, "train_sgd_routes", side_effect=near_limit):
            model.train_routes([route], eta=0.001)

    def test_route_usage_rolls_over_to_unbounded_python_counts(self) -> None:
        for optimizer in ("sgd", "adam"):
            model, route = single_awake_route(optimizer)
            model._route_usage[0] = model._usage_bound = (1 << 64) - ROWS
            model.train_routes([route], eta=0.001)
            self.assertEqual(model.usage, [1 << 64, 0, 0])
            self.assertEqual(model.experts[0].network._adam_steps, int(optimizer == "adam"))

    def test_failed_sequence_does_not_publish_partial_usage(self) -> None:
        model = team(keep=1)
        route = TrainingRoute(noise(ROWS * INPUTS), noise(ROWS * OUTPUTS))

        def reject(*args: object) -> bool:
            args[7]["usage"][0] += 1
            return False

        with patch.object(_cpu, "train_sgd_routes", side_effect=reject):
            with self.assertRaisesRegex(ValueError, "native route training rejected"):
                model.train_routes([route], eta=0.001)
        self.assertEqual(model.usage, [0, 0, 0])

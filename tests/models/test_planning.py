"""Trust-weighted values of independent plan forecasts."""

from __future__ import annotations

from array import array
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import Mock

from elisa_learn._credit._buffers import native_rows
from elisa_learn.models import BeliefPlanner, Imagined

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


def forecast(positions: list[int], spreads: list[int], rewards: list[int], ended: list[float]) -> SimpleNamespace:
    def frames(values: Sequence[float], *shape: int) -> memoryview[float]:
        return memoryview(array("f", values)).cast("B").cast("f", shape)

    result = Imagined(frames(positions, 2, 2, 1), frames(spreads, 2, 2, 1),
                      frames(rewards, 2, 2), frames(ended, 2, 2))
    return SimpleNamespace(imagine=lambda plans: result)


class PlanScoreTests(unittest.TestCase):
    plans = [[0, 1], [1, 0]]

    def setUp(self) -> None:
        self.first = forecast([0, 1, 0, 1], [1] * 4, [2, 3, 8, -4], [1, 0.5, 0, 0])
        self.second = forecast([4, 1, 0, 1], [5] * 4, [6, 1, 4, 8], [0, 1, 0, 0])

    def test_discount_survival_caution_and_between_model_variance(self) -> None:
        planner = BeliefPlanner([self.first, self.second], gamma=0.5, caution=0.25, curiosity=3)
        planner.belief._trust[:] = array("d", [0.75, 0.25])
        # Averages of (2, 2) and (8, 1), minus 1 for total uncertainty.
        # Only the first plan has disagreement, 3 / 2 at its first step.
        output = array("d", [-1, -1])
        planner.scores_into(self.plans, output)
        self.assertEqual(output.tolist(), [7, 0.75])
        self.assertEqual(planner.scores(self.plans), output.tolist())

    def test_changed_settings_reach_the_next_scores(self) -> None:
        planner = BeliefPlanner([self.first, self.second], gamma=0.5, caution=0.25, curiosity=3)
        planner.scores(self.plans)
        planner.gamma, planner.caution, planner.curiosity = 0.9, 0.0, 0.0
        fresh = BeliefPlanner([self.first, self.second], gamma=0.9)
        fresh.belief._trust[:] = planner.belief._trust
        self.assertEqual(planner.scores(self.plans), fresh.scores(self.plans))

    def test_custom_value_replaces_reward_once_per_model_and_keeps_caution(self) -> None:
        calls = []

        def value(imagined: Imagined) -> Iterator[Any]:
            calls.append(imagined)
            return iter([10, 3])

        planner = BeliefPlanner([self.first, self.second], score=value, caution=0.5)
        self.assertEqual(planner.scores(self.plans), [7, 0])
        self.assertEqual(len(calls), 2)

    def test_reject_incompatible_shapes_before_publishing_scores(self) -> None:
        planner = BeliefPlanner([self.first, self.second])
        scores = array("d", [9, 9])
        bad = self.second.imagine(self.plans)
        self.second.imagine = Mock(return_value=bad._replace(ended=bad.ended.cast("B").cast("f", (1, 4))))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            planner.scores_into(self.plans, scores)
        self.assertEqual(scores.tolist(), [9, 9])
        for invalid in (array("d", [0]), array("f", [0, 0])):
            with self.assertRaises(ValueError):
                planner.scores_into(self.plans, invalid)


class NativeRowTests(unittest.TestCase):
    def test_contiguous_buffer_of_any_shape_is_borrowed_as_it_is(self) -> None:
        grid = memoryview(array("f", range(6))).cast("B").cast("f", (2, 3))
        self.assertIs(native_rows(grid), grid)

    def test_other_values_become_one_contiguous_row(self) -> None:
        spaced = memoryview(array("f", range(6)))[::2]
        self.assertEqual(native_rows(spaced).tolist(), [0, 2, 4])
        self.assertTrue(native_rows(spaced).c_contiguous)
        self.assertEqual(list(native_rows([[1, 2], [3]])), [1, 2, 3])
        with self.assertRaises(TypeError):
            native_rows(array("d", [1]))

"""Live-state isolation and bounded, batched successor search."""

from __future__ import annotations

from array import array
from itertools import product
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import patch

from elisa_learn import SuccessorPlanner, SuccessorPredictor
from elisa_learn import _planning
from tests.interruptions import interrupt_in, needs_signals

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.625, "tau_r": 0.25}


def predictor(descriptors: tuple[tuple[float], tuple[float]] | None = None) -> SuccessorPredictor:
    return SuccessorPredictor(1, 2, (4, 3), 2, 2, seed=29, action_descriptors=descriptors, **TIMING)


class SuccessorSearch(unittest.TestCase):
    def test_all_paths_match_separately_replayed_recurrent_states(self) -> None:
        warmup = [(0.9, -0.4), (0.1, 0.2)]
        paths = tuple(product((0, 1), repeat=4))
        for descriptors in (None, ((-1.0,), (1.0,))):
            with self.subTest(descriptors=descriptors):
                source = predictor(descriptors)
                source.encode(warmup)
                before = source.network.state_dict()
                planner = SuccessorPlanner(source, beam_width=16)

                def score(features: tuple[float, ...], path: tuple[int, ...]) -> float:
                    return features[0] - 0.9 * features[1]

                # This exhaustive oracle intentionally starts each path independently
                # from the same real prefix. Its layer state serves as the reference.
                outcomes = {}
                for path in paths:
                    branch = predictor(descriptors)
                    observations = warmup
                    for action in path:
                        rates = branch.encode(observations)
                        hidden = tuple(rates[-1, 0, feature] for feature in range(rates.shape[-1]))
                        predicted, = branch.predict(hidden, actions=(action,))
                        observations = [predicted]
                    outcomes[path] = predicted
                best = max(paths, key=lambda path: score(outcomes[path], path))
                found = planner.plan(warmup[-1], (0, 1), score, horizon=4)
                self.assertEqual(found.actions, best)
                for actual, expected in zip(found.features, outcomes[best]):
                    self.assertAlmostEqual(actual, expected, places=6)
                self.assertEqual(found.evaluations, 30)
                self.assertEqual(found.imagined_steps, 14)
                self.assertEqual(source.network.state_dict(), before)

    def test_early_goal_and_strict_budget_leave_live_network_untouched(self) -> None:
        model = predictor()
        model.encode([(0.7, 0.2)])
        saved = model.network.state_dict()
        planner = SuccessorPlanner(model, beam_width=3)
        terminal = planner.plan((0.7, 0.2), (0, 1), lambda f, path: -float(path[0]), horizon=9,
                                terminal=lambda f, path: path == (1,))
        self.assertEqual(terminal.actions, (1,))
        self.assertTrue(terminal.terminal)
        self.assertEqual(terminal.imagined_steps, 0)
        limited = planner.plan((0.7, 0.2), (0, 1), lambda f, path: f[0], horizon=9, max_evaluations=3)
        self.assertEqual(limited.evaluations, 3)
        self.assertEqual(limited.imagined_steps, 2)
        self.assertEqual(model.network.state_dict(), saved)

    def test_actions_can_depend_on_imagined_observation_and_all_branches_share_a_budget(self) -> None:
        model = predictor()
        model.encode([(1.0, 0.0)])
        visited = []

        def candidates(observation: tuple[float, ...], path: tuple[int, ...]) -> tuple[int]:
            visited.append((observation, path))
            return (1,) if not path else (0,)

        result = SuccessorPlanner(model, to_observation=lambda features: (0.0, 1.0)).plan(
            (1.0, 0.0), candidates, lambda f, path: f[1], horizon=4, max_evaluations=2)
        self.assertEqual(result.actions, (1, 0))
        self.assertEqual(visited, [((1.0, 0.0), ()), ((0.0, 1.0), (1,))])

    @needs_signals
    def test_ctrl_c_right_before_a_callback_ends_the_search(self) -> None:
        source = predictor()
        source.encode([(0.9, -0.4)])

        class Interrupted(_planning.Judge):
            def __init__(self, *arguments: Any, **options: Any) -> None:
                super().__init__(*arguments, **options)
                interrupt_in(self.callbacks, "look")

        planner = SuccessorPlanner(source, beam_width=4)
        with patch.object(_planning, "Judge", Interrupted), self.assertRaises(KeyboardInterrupt):
            planner.plan((0.9, -0.4), (0, 1), lambda features, path: features[0], horizon=4)
        self.assertEqual(len(planner.plan((0.9, -0.4), (0, 1), lambda features, path: features[0], horizon=4).actions), 4)

    def test_empty_menu_and_callback_failure_can_be_retried(self) -> None:
        model = predictor()
        model.encode([(0.2, 1.0)])
        planner = SuccessorPlanner(model)
        self.assertIsNone(planner.plan((0.2, 1.0), (), lambda f, path: 0.0, horizon=3))
        with self.assertRaisesRegex(ValueError, "finite"):
            planner.plan((0.2, 1.0), (1,), lambda f, path: float("nan"), horizon=3)
        self.assertEqual(planner.plan((0.2, 1.0), (1,), lambda f, path: 0.0, horizon=1).actions, (1,))

    def test_graph_search_discards_revisits_and_provides_forecasts_for_reuse(self) -> None:
        def frame(cell: int) -> tuple[float, ...]:
            return tuple(float(feature == cell) for feature in range(5))

        def key(features: tuple[float, ...]) -> int:
            return max(range(len(features)), key=features.__getitem__)

        def transition(cell: int, action: int) -> int:
            return max(0, cell - 1) if action == 0 else min(4, cell + 1)

        from math import tanh

        model = SuccessorPredictor(1, 5, (5,), 2, 5, dt=0.125, tau_m=0.125, tau_r=0.125)
        hidden, output = model.network.layers
        for coordinate in range(5):
            hidden.weights[5 * coordinate:5 * (coordinate + 1)] = array("f", frame(coordinate))
        for action, cell, feature in product(range(2), range(5), range(5)):
            output.weights[(action * 5 + feature) * 5 + cell] = (
                1.0 / tanh(1.0) if transition(cell, action) == feature else 0.0)
        start = frame(0)
        model.observe([start])
        checkpoint = model.network.state_dict()
        planner = SuccessorPlanner(model, state_key=key, to_observation=lambda f: frame(key(f)))
        found = planner.plan(start, (0, 1), lambda f, path: -abs(key(f) - 4), terminal=lambda f, path: key(f) == 4,
                             horizon=6, search="graph", max_evaluations=8)
        self.assertTrue(found.terminal)
        self.assertEqual(found.actions, (1, 1, 1, 1))
        self.assertEqual(tuple(map(key, found.predictions)), (1, 2, 3, 4))
        self.assertEqual(found.features, found.predictions[-1])
        self.assertEqual(found.evaluations, 8)
        self.assertEqual(found.imagined_steps, 3)
        self.assertEqual(model.network.state_dict(), checkpoint)

    def test_equal_scores_keep_the_first_candidate_in_searches_of_any_length(self) -> None:
        model = predictor()
        model.encode([(0.7, 0.2)])
        planner = SuccessorPlanner(model, beam_width=20, state_key=tuple)
        beam = planner.plan((0.7, 0.2), (1, 0), lambda f, path: 0.5, horizon=6)
        self.assertEqual((beam.actions, beam.evaluations, beam.imagined_steps), ((1,) * 6, 102, 50))
        graph = planner.plan((0.7, 0.2), (1, 0), lambda f, path: 0.5, horizon=6, search="graph")
        self.assertEqual((graph.actions, graph.evaluations, graph.imagined_steps), ((1,), 126, 62))

    def test_can_search_a_catalog_only_available_at_decision_time(self) -> None:
        model = predictor(((-1.0,), (1.0,)))
        observation = (0.8, 0.3)
        hidden = model.encode([observation])
        descriptors = ((0.4,), (-0.7,), (1.9,))
        expected = model.predict_descriptors(tuple(hidden[-1, 0, row] for row in range(hidden.shape[2])),
                                             descriptors)
        found = SuccessorPlanner(model, action_descriptors=descriptors).plan(
            observation, (2,), lambda f, path: f[0], horizon=1)
        self.assertEqual(found.actions, (2,))
        for actual, target in zip(found.features, expected[2]):
            self.assertAlmostEqual(actual, target, places=6)

"""Bayesian successor branches, search accounting, and live state isolation."""

from __future__ import annotations

from typing import Any
import unittest
from unittest.mock import patch

from elisa_learn import ContingentSuccessorPlanner, MultilayerGLE, ObservationOutcome, SuccessorPredictor
from elisa_learn._planning import _contingent
from tests.interruptions import interrupt_in, needs_signals

BEGIN = (-1.0,)
INSPECT = 2
ACTIONS = (0, 1, INSPECT)


def predictors() -> tuple[SuccessorPredictor, ...]:
    models = tuple(SuccessorPredictor(1, 1, (4, 3), len(ACTIONS), 2, seed=13,
                                      dt=0.125, tau_m=0.625, tau_r=0.25) for _ in range(2))
    for index, model in enumerate(models):
        model.observe([(float(index),)])
    return models


def outcomes(mode: int, action: int, forecast: tuple[float, ...]) -> tuple[ObservationOutcome, ...]:
    if action != INSPECT:
        return (ObservationOutcome((), 1.0, float(action == mode), True),)
    probability = 0.8 if mode else 0.2
    return (ObservationOutcome((0.0,), 1 - probability, -0.05),
            ObservationOutcome((1.0,), probability, -0.05))


class ContingentPlanning(unittest.TestCase):
    def test_nonterminal_outcome_with_empty_menu_needs_no_imagined_step(self) -> None:
        models = predictors()
        encodes = []

        def encode(mode: int, observation: tuple[float, ...]) -> tuple[float, ...]:
            encodes.append(observation)
            return observation

        def menu(observation: tuple[float, ...]) -> tuple[int, ...]:
            return (INSPECT,) if observation == BEGIN else (() if observation == (0.0,) else (1,))

        result = ContingentSuccessorPlanner(models, to_observation=encode).plan(
            BEGIN, (1, 1), menu, outcomes, horizon=2, max_evaluations=14)
        self.assertIsNone(result.decision.after((0.0,)).decision)
        self.assertEqual(result.decision.after((1.0,)).decision.action, 1)
        self.assertEqual(result.imagined_steps, 2)
        self.assertEqual(encodes, [(1.0,), (1.0,)])

    def test_one_inspection_forks_only_on_visible_evidence(self) -> None:
        models = predictors()
        states = tuple(model.network.state_dict() for model in models)
        planner = ContingentSuccessorPlanner(models)

        def actions(observation: tuple[float, ...]) -> tuple[int, ...]:
            return ACTIONS if observation == BEGIN else (0, 1)

        result = planner.plan(BEGIN, (5, 5), actions, outcomes, horizon=2, max_evaluations=20, discount=0.9)
        self.assertEqual(result.completed_depth, 2)
        self.assertEqual(result.decision.action, INSPECT)
        self.assertAlmostEqual(result.decision.expected_reward, -0.05 + 0.9 * 0.8)
        for reading in (0, 1):
            branch = result.decision.after((reading,))
            self.assertAlmostEqual(branch.probability, 0.5)
            self.assertAlmostEqual(branch.posterior[reading], 0.8)
            self.assertEqual(branch.decision.action, reading)
        self.assertIsNone(result.decision.after((2.0,)))
        self.assertIsNone(result.decision.after((1.0,), terminal=True))
        self.assertEqual(tuple(model.network.state_dict() for model in models), states)

    def test_unobservable_alternatives_are_merged_and_terminal_mass_is_weighted(self) -> None:
        def decoder(mode: int, action: int,
                    forecast: tuple[float, ...]) -> tuple[ObservationOutcome, ObservationOutcome]:
            return (ObservationOutcome((0.0,), 0.3, 2.0 * mode, True),
                    ObservationOutcome((0.0,), 0.7, float(mode), True))

        result = ContingentSuccessorPlanner(predictors()).plan(
            BEGIN, (1, 3), (0,), decoder, horizon=4, max_evaluations=8)
        self.assertEqual(result.completed_depth, 4)
        self.assertEqual(result.imagined_steps, 0)
        terminal, = result.decision.branches
        self.assertTrue(terminal.terminal)
        self.assertAlmostEqual(terminal.posterior[0], 0.25)
        self.assertAlmostEqual(terminal.posterior[1], 0.75)
        self.assertIsNone(terminal.decision)
        self.assertAlmostEqual(result.decision.expected_reward, 0.75 * (0.3 * 2.0 + 0.7))

    @needs_signals
    def test_ctrl_c_right_before_a_callback_ends_the_search(self) -> None:
        class Interrupted(_contingent._Judge):
            def __init__(self, *arguments: Any) -> None:
                super().__init__(*arguments)
                interrupt_in(self.callbacks, "look")

        planner = ContingentSuccessorPlanner(predictors())
        with patch.object(_contingent, "_Judge", Interrupted), self.assertRaises(KeyboardInterrupt):
            planner.plan(BEGIN, (1, 1), ACTIONS, outcomes, horizon=2, max_evaluations=100)
        self.assertEqual(planner.plan(BEGIN, (1, 1), ACTIONS, outcomes, horizon=2, max_evaluations=100).completed_depth, 2)

    def test_partial_depth_and_exact_cache_keep_budget_accounting(self) -> None:
        models = predictors()
        inputs = []
        requests = []

        def encode(mode: int, observation: tuple[float, ...]) -> tuple[float, ...]:
            inputs.append((mode, observation))
            return (0.0,)

        def decode(mode: int, action: int, forecast: tuple[float, ...]) -> tuple[ObservationOutcome, ...]:
            requests.append((mode, action, forecast))
            return outcomes(mode, action, forecast)

        planner = ContingentSuccessorPlanner(models, to_observation=encode)
        shallow = planner.plan(BEGIN, (0.5, 0.5), ACTIONS, decode, horizon=3, max_evaluations=7)
        self.assertEqual(shallow.completed_depth, 1)
        self.assertEqual(shallow.evaluations, 6)
        self.assertEqual(shallow.distinct_forecasts, 6)
        self.assertEqual(shallow.decision.action, 0)
        self.assertIsNone(planner.plan(BEGIN, (0.5, 0.5), ACTIONS, decode, horizon=2, max_evaluations=5))
        requests.clear()
        deep = planner.plan(BEGIN, (0.5, 0.5), ACTIONS, decode, horizon=2, max_evaluations=32)
        self.assertEqual(deep.completed_depth, 2)
        self.assertEqual(deep.evaluations, 24)
        self.assertLessEqual(deep.distinct_forecasts, 12)
        self.assertGreater(deep.distinct_forecasts, 6)
        self.assertEqual(len(requests), deep.distinct_forecasts)
        self.assertEqual(len(inputs), 4)
        self.assertEqual(deep.imagined_steps, 2)

    def test_sibling_forecasts_match_independent_recurrent_replays(self) -> None:
        models = predictors()

        def encoded(slot: int, observation: tuple[float, ...]) -> tuple[float, ...]:
            return (observation[0] + slot,)

        observations = ((0.0,), (1.0,))
        forecast_rewards = {}
        for observation in observations:
            for slot, replay in enumerate(predictors()):
                hidden = replay.encode([encoded(slot, observation)])
                rates = tuple(hidden[-1, 0, feature] for feature in range(hidden.shape[-1]))
                expected, = replay.predict(rates, actions=(0,))
                forecast_rewards[slot, observation] = expected[0]

        def decode(mode: int, action: int, forecast: tuple[float, ...]) -> tuple[ObservationOutcome, ...]:
            if action == INSPECT:
                return tuple(ObservationOutcome(observation, 0.5) for observation in observations)
            return (ObservationOutcome((), 1, forecast[0], terminal=True),)

        planner = ContingentSuccessorPlanner(models, to_observation=encoded)
        result = planner.plan(BEGIN, (1, 1), lambda observation: (INSPECT,) if observation == BEGIN else (0,),
                              decode, horizon=2, max_evaluations=10)
        for observation in observations:
            branch = result.decision.after(observation)
            expected = sum(forecast_rewards[slot, observation] for slot in range(len(models))) / len(models)
            self.assertAlmostEqual(branch.decision.expected_reward, expected, places=6)

    def test_layers_that_another_network_holds_plan_as_their_own_do(self) -> None:
        def plan(models: tuple[SuccessorPredictor, ...]) -> object:
            return ContingentSuccessorPlanner(models).plan(
                BEGIN, (1, 1), (0,), lambda mode, action, forecast: (ObservationOutcome((), 1.0, forecast[0], True),),
                horizon=1, max_evaluations=2)

        models = predictors()
        expected = plan(models)
        holder = MultilayerGLE(models[0].network.layers)
        holder.run([[[1.0]]], [[[0.0] * 6]], dt=0.125, tau_m=0.625, tau_r=0.25, eta=0.0)
        moved = plan(models)
        self.assertNotEqual(moved, expected)
        # The planner reads the row where it is now, and leaves the layers to the network that holds them.
        self.assertEqual(plan(models), moved)
        self.assertIs(holder.layers[0].weights, models[0].network.layers[0].weights)

    def test_invalid_likelihood_is_rejected_and_zero_prior_is_skipped(self) -> None:
        planner = ContingentSuccessorPlanner(predictors(), max_outcomes=2)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            planner.plan(BEGIN, (0, 1), (0,), lambda *_: (ObservationOutcome((), 0.25),),
                         horizon=1, max_evaluations=2)
        visited = []

        def decoder(mode: int, action: int, forecast: tuple[float, ...]) -> tuple[ObservationOutcome, ...]:
            visited.append(mode)
            return outcomes(mode, action, forecast)

        result = planner.plan(BEGIN, (0, 1), ACTIONS, decoder, horizon=1, max_evaluations=3)
        self.assertEqual(result.evaluations, 3)
        self.assertEqual(result.decision.expected_reward, 1.0)
        self.assertEqual(visited, [1, 1, 1])


if __name__ == "__main__":
    unittest.main()

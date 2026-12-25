"""Posterior updates, informative probes, novelty, and context switch recovery."""

from __future__ import annotations

from array import array
from functools import partial
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import SuccessorAdapter, SuccessorContextFilter, SuccessorPredictor

if TYPE_CHECKING:
    from elisa_learn import SuccessorSnapshot
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.125, "tau_r": 0.125}


def bank(vectors: dict[str, tuple[float, ...]],
         hidden_indices: tuple[int, ...] | None = ()) -> tuple[SuccessorAdapter, dict[str, Any], SuccessorSnapshot]:
    first = next(iter(vectors.values()))
    predictor = SuccessorPredictor(1, 1, (2,), len(first), 1, seed=29, **TIMING)
    head = predictor.network.layers[-1]
    head.weights[:] = array("f", [0.0]) * len(head.weights)
    head.bias[:] = array("f", [0.0]) * len(head.bias)
    adapter = SuccessorAdapter(predictor, hidden_indices=hidden_indices, prior_precision=0.01, observation_variance=0.04)
    empty = adapter.state_dict()
    states = {}
    predictor.observe([(0.0,)])
    moment = adapter.capture()
    for label, actions in vectors.items():
        adapter.load_state_dict(empty)
        for action, value in enumerate(actions):
            adapter.update(moment, action, (value,))
        states[label] = adapter.state_dict()
    adapter.load_state_dict(empty)
    return adapter, states, moment


class ContextRecognition(unittest.TestCase):
    def test_bayesian_weights_match_direct_predictive_likelihood(self) -> None:
        adapter, states, moment = bank({"left": (-1.0,), "right": (1.0,)})
        recognizer = SuccessorContextFilter(adapter, states, unknown_prior=0)
        recognizer.reset(prior={"left": 3.0, "right": 1.0})
        scores = []
        for key, probability in recognizer.belief.probabilities:
            adapter.load_state_dict(states[key])
            forecast, = adapter.predict(moment)
            actual, = forecast.features
            variance = 0.04 + forecast.variance
            scores.append(probability * exp(-0.5 * (0.1 - actual) ** 2 / variance) / variance ** 0.5)
        belief = recognizer.observe(moment, 0, (0.1,))
        self.assertAlmostEqual(dict(belief.probabilities)["right"], scores[1] / sum(scores), places=13)
        self.assertEqual(belief.unknown_probability, 0.0)

    def test_a_belief_goes_on_from_a_file(self) -> None:
        adapter, states, moment = bank({"left": (-1.0, 0.5), "right": (1.0, 0.5)})
        first = SuccessorContextFilter(adapter, states, switch_probability=0.1)
        other = SuccessorContextFilter(adapter, states)
        other.probe_scores(moment, actions=(0, 1))
        first.observe(moment, 0, (0.4,))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "belief"
            first.save(path)
            self.assertEqual(other.restore(path), first.belief)
            with self.assertRaisesRegex(ValueError, "another number"):
                SuccessorContextFilter(adapter, {"left": states["left"]}).restore(path)
        self.assertEqual(other.probe_scores(moment, actions=(0, 1)), first.probe_scores(moment, actions=(0, 1)))
        self.assertEqual(other.observe(moment, 0, (0.6,)), first.observe(moment, 0, (0.6,)))
        first.activate("right")
        self.assertEqual(adapter.state_dict(), states["right"])

    def test_active_probe_drops_already_resolved_questions(self) -> None:
        vectors = {"00": (-1, -1, 0.0), "01": (-1, 1, 0.0), "10": (1, -1, 0.0), "11": (1, 1, 0.0)}
        adapter, states, moment = bank(vectors)
        fixed = adapter.predictor.network.state_dict()
        recognizer = SuccessorContextFilter(adapter, states, unknown_prior=0.0)
        scores = recognizer.probe_scores(moment, actions=(0, 1, 2))
        recognizer.observe(moment, 0, (1.0,))
        self.assertAlmostEqual(scores[0], scores[1])
        self.assertEqual(scores[2], 0.0)
        self.assertIsNone(recognizer.belief.resolve())
        updated = recognizer.probe_scores(moment, actions=(0, 1, 2))
        self.assertEqual(updated, recognizer.probe_scores(moment, actions=(0, 1, 2)))
        # What was kept from the first probe gives the scores that new forecasts give.
        fresh = SuccessorContextFilter(adapter, states, unknown_prior=0.0)
        fresh.observe(moment, 0, (1.0,))
        self.assertEqual(updated, fresh.probe_scores(moment, actions=(0, 1, 2)))
        self.assertGreater(updated[1], updated[0])
        self.assertEqual(recognizer.observe(moment, 1, (-1.0,)).resolve(), "10")
        self.assertEqual(adapter.predictor.network.state_dict(), fixed)

    def test_cached_scores_match_general_scores_for_a_constant_hidden_design(self) -> None:
        vectors = {"00": (-1, -1, 0.0), "01": (-1, 1, 0.0), "10": (1, -1, 0.0), "11": (1, 1, 0.0)}
        fixed, states, moment = bank(vectors)
        dynamic, other_states, other_moment = bank(vectors, hidden_indices=None)
        self.assertEqual(moment.hidden, (0.0, 0.0))
        cached = SuccessorContextFilter(fixed, states, switch_probability=0.05)
        general = SuccessorContextFilter(dynamic, other_states, switch_probability=0.05)
        for action, actual in ((0, 1.1), (1, -0.85)):
            cached.observe(moment, action, (actual,))
            general.observe(other_moment, action, (actual,))
            left = cached.probe_scores(moment, actions=(0, 1, 2))
            right = general.probe_scores(other_moment, actions=(0, 1, 2))
            for value, expected in zip(left, right):
                self.assertAlmostEqual(value, expected, places=12)

    def test_a_recorded_stretch_does_what_single_steps_do(self) -> None:
        for hidden in ((), None):
            adapter, states, moment = bank({"left": (-1.0, 0.5), "right": (1.0, 0.5)}, hidden_indices=hidden)
            steps = [(0, 0.3), (1, 0.4), (0, -0.7), (0, -1.2)]
            single, whole = (SuccessorContextFilter(adapter, states, switch_probability=0.1) for _ in range(2))
            expected = [single.observe(moment, action, (value,)) for action, value in steps]
            chances = whole.follow(moment.hidden * 4, moment.rates * 4, [action for action, _ in steps], [value for _, value in steps])
            self.assertEqual(chances.tolist(), [[*dict(one.probabilities).values(), one.unknown_probability] for one in expected])
            self.assertEqual(whole.belief, single.belief)
            with self.assertRaisesRegex(ValueError, "fit the predictor"):
                whole.follow(moment.hidden, moment.rates, [0], [0.0, 0.0])
            with self.assertRaises(ValueError):
                whole.follow(moment.hidden, moment.rates, [2], [0.0])
            self.assertEqual(whole.belief, single.belief)
            # The step before the one that nothing can explain counts.
            with self.assertRaises(FloatingPointError):
                whole.follow(moment.hidden * 2, moment.rates * 2, [0, 0], [0.1, float("inf")])
            self.assertEqual(whole.belief, single.observe(moment, 0, (0.1,)))

    def test_a_stretch_is_read_in_whatever_its_numbers_are_kept(self) -> None:
        adapter, states, moment = bank({"left": (-1.0, 0.5), "right": (1.0, 0.5)}, hidden_indices=None)
        rows = [value / 8 for value in range(3 * len(moment.hidden))], [value / 4 for value in range(3 * len(moment.rates))], [0.25, -0.5, 1.0]
        actions, answers = [0, 1, 0], []
        for numbers in (list, tuple, iter, partial(array, "f"), partial(array, "d"), lambda row: memoryview(array("f", row)).toreadonly(),
                        lambda row: memoryview(array("d", row)).cast("B").cast("d", (1, len(row))), lambda row: memoryview(array("d", (part for value in row for part in (value, 9.0))))[::2]):
            for indices in (list, iter, partial(array, "B"), partial(array, "q"), partial(array, "Q"), lambda row: memoryview(array("Q", row)).toreadonly()):
                known = SuccessorContextFilter(adapter, states)
                answers.append((known.follow(numbers(rows[0]), numbers(rows[1]), indices(actions), numbers(rows[2])).tolist(), known.belief))
        self.assertEqual(answers, [answers[0]] * len(answers))
        before = known.belief
        for wrong in ([0, 1, 2], [0, -1, 0], array("q", [0, -1, 0])):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                known.follow(*rows[:2], wrong, rows[2])
        with self.assertRaises(ValueError):
            known.probe_scores(moment, actions=[0, 2])
        with self.assertRaises(TypeError):
            known.follow(*rows[:2], [0.0, 1.0, 0.0], rows[2])
        self.assertEqual(known.belief, before)

    def test_novel_evidence_abstains_and_does_not_rewrite_the_bank(self) -> None:
        adapter, states, moment = bank({"left": (-1.0,), "right": (1.0,)})
        recognizer = SuccessorContextFilter(adapter, states)
        before = adapter.state_dict()
        belief = recognizer.observe(moment, 0, (4.0,))
        self.assertGreater(belief.unknown_probability, 0.99)
        self.assertIsNone(belief.resolve())
        self.assertEqual(adapter.state_dict(), before)
        recognizer.activate("left")
        restored = adapter.state_dict()
        adapter.update(moment, 0, (30.0,))
        recognizer.activate("left")
        self.assertEqual(adapter.state_dict(), restored)
        before = recognizer.belief
        with self.assertRaises(ValueError):
            recognizer.observe(moment, 0, (float("nan"),))
        self.assertEqual(recognizer.belief, before)

    def test_switch_prior_can_recover_after_sustained_old_evidence(self) -> None:
        adapter, states, moment = bank({"left": (-1.0,), "right": (1.0,)})
        switching = SuccessorContextFilter(adapter, states, unknown_prior=0.0, switch_probability=0.04)
        fixed = SuccessorContextFilter(adapter, states, unknown_prior=0.0)
        for _ in range(12):
            for recognizer in (fixed, switching):
                self.assertEqual(recognizer.observe(moment, 0, (-1.0,)).resolve(), "left")
        self.assertEqual(fixed.observe(moment, 0, (1.0,)).resolve(), "left")
        self.assertEqual(switching.observe(moment, 0, (1.0,)).resolve(), "right")


if __name__ == "__main__":
    unittest.main()

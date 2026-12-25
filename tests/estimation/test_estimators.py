"""Estimators of hidden states against what they should find."""

from __future__ import annotations

from array import array
from copy import deepcopy
from math import log, pi, sqrt
from random import Random
from typing import Any
import unittest

from elisa_learn.estimation import CategoricalFilter, ExtendedKalmanFilter, KalmanFilter, MixtureEstimator

MOVE, SEE = [[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]]


def kalman(**changes: Any) -> KalmanFilter:
    return KalmanFilter(MOVE, SEE, **dict(dict(mean=[0.0, 0.0], covariance=[4.0, 4.0], noise=[0.01, 0.04],
                                               observation_noise=[0.25]), **changes))


class LinearSequenceTests(unittest.TestCase):
    def test_a_reset_filter_goes_on_as_a_new_one(self) -> None:
        model = kalman()
        scores = array("d", [0.0]) * 4
        model.filter_into(array("d", [1, 2, 3, 4]), scores)
        model.reset()
        model.correct([4.0])
        observations = array("d", [-1, 5, 0, 3])
        model.filter_into(observations, scores, dt=0.25)
        reference = kalman()
        reference.correct([4.0])
        for value, score in zip(observations, scores):
            reference.predict(dt=0.25)
            self.assertEqual(reference.correct([value]), score)
        self.assertEqual(model.smooth(), reference.smooth())

    def test_transition_changes_and_mixed_batches_do_not_reuse_stale_moves(self) -> None:
        transition = [row[:] for row in MOVE]
        model = KalmanFilter(transition, SEE, mean=[0, 0], covariance=[4, 4],
                             noise=[0.01, 0.04], observation_noise=[0.25])
        observations = array("d", [2, 1, -1])
        scores = array("d", [0.0]) * 3
        model.filter_into(observations, scores)
        transition[0][1] = 0.25
        for _ in range(2):
            model.reset()
            model.filter_into(observations, scores)
            reference = KalmanFilter(transition, SEE, mean=[0, 0], covariance=[4, 4],
                                     noise=[0.01, 0.04], observation_noise=[0.25])
            for value in observations:
                reference.predict()
                reference.correct([value])
            self.assertEqual(model.smooth(), reference.smooth())
            model.filter_into(observations, scores)
            self.assertEqual(len(model.smooth()), 7)

    def test_failed_reuse_keeps_the_reset_state_and_allows_retry(self) -> None:
        model = kalman(observation_noise=[-100.0])
        scores = array("d", [0.0]) * 2
        missing = array("d", [float("nan")]) * 2
        model.filter_into(missing, scores)
        expected = model.smooth()
        model.reset()
        before = model.belief()
        try:
            model.filter_into(array("d", [float("nan"), 1.0]), scores)
        except ValueError as error:
            saved = error
        else:
            self.fail("expected a failed observation")
        self.assertEqual(model.smooth(), [before])
        model.filter_into(missing, scores)
        self.assertEqual(model.smooth(), expected)
        model.predict()
        self.assertIsNotNone(saved.__traceback__)
        self.assertEqual(len(model.smooth()), 4)


    def test_controlled_batches_match_single_steps_including_smoothing(self) -> None:
        def build() -> KalmanFilter:
            return KalmanFilter(MOVE, [[1.0, 0.5], [0.0, 1.0]], mean=[0.0, 1.0],
                                covariance=[2.0, 1.0], noise=[0.01, 0.02],
                                observation_noise=[[0.2, 0.05], [0.05, 0.1]], control=[[0.5], [1.0]])

        batch, single = build(), build()
        generator = Random(4)
        for steps in (1, 5, 12):
            actions = array("d", (generator.random() for _ in range(steps)))
            observations = array("d", (generator.random() if i % 5 < 3 else float("nan")
                                        for i in range(steps * 2)))
            scores = array("d", [0.0]) * steps
            batch.filter_into(observations, scores, actions=actions, dt=0.5)
            for i, action in enumerate(actions):
                single.predict([action], dt=0.5)
                self.assertAlmostEqual(single.correct(observations[2 * i:2 * i + 2]), scores[i], places=11)
            self.assertEqual(batch.belief(), single.belief())
            self.assertEqual(batch.smooth(), single.smooth())
            for model in (batch, single):
                model.predict()
                model.correct([None, 0.5])

    def test_cancelled_large_terms_keep_the_small_state_component(self) -> None:
        model = KalmanFilter([[1, 1, 1], [0, 1, 0], [0, 0, 1]], [[1, 0, 0]],
                             mean=[1e16, 1.0, -1e16], covariance=[1.0] * 3,
                             noise=[1.0] * 3, observation_noise=[1.0])
        model.filter_into(array("d", [float("nan")]), array("d", [0.0]))
        self.assertEqual(model.belief().mean[0], 1.0)

    def test_failed_sequence_does_not_publish_a_partial_history(self) -> None:
        model = kalman(observation_noise=[-100.0])
        before = model.belief()
        with self.assertRaises(ValueError):
            model.filter_into(array("d", [float("nan"), 1.0]), array("d", [0.0, 0.0]))
        self.assertEqual(model.belief(), before)
        self.assertEqual(model.smooth(), [before])

    def test_fixed_model_checks_dimensions_and_empty_inputs(self) -> None:
        model = kalman()
        model.filter_into(array("d"), array("d"))
        with self.assertRaises(ValueError):
            model.filter_into(array("d", [2.0]), array("d"))
        with self.assertRaises(ValueError):
            model.filter_into(array("d", [2.0]), array("d", [0.0]), actions=array("d", [1.0]))
        self.assertEqual(len(model.smooth()), 1)
        scores = array("d", [-1.0])
        model.filter_into(array("d", [float("nan")]), scores)
        self.assertEqual(scores[0], 0.0)
        self.assertEqual(len(model.smooth()), 2)


class KalmanTests(unittest.TestCase):
    def test_packed_history_is_reusable_and_does_not_change_filtering(self) -> None:
        from array import array

        model = kalman()
        model.correct([0.5])
        self.assertEqual(model.smooth(), [model.belief()])
        for step in range(6):
            model.predict(dt=0.5)
            if step % 2:
                model.correct([step])
        final = model.belief()
        expected = model.smooth()
        means, squares = array("d", [0]) * 14, array("d", [0]) * 28
        for _ in range(2):
            model.smooth_into(means, squares)
            self.assertEqual(list(means), [x for belief in expected for x in belief.mean])
            self.assertEqual(list(squares), [x for belief in expected for row in belief.covariance for x in row])
            self.assertEqual(model.belief(), final)
        model.predict()
        with self.assertRaisesRegex(ValueError, "separate double arrays"):
            model.smooth_into(means, squares)
        self.assertEqual(len(model.smooth()), 8)
        model.reset()
        self.assertEqual(model.smooth(), [model.belief()])

    def test_smoothing_leaves_the_track_and_ends_at_the_belief(self) -> None:
        model = kalman()
        for step in range(12):
            model.predict(dt=0.5 + step % 2)
            model.correct([step])
            model.correct([step + 0.5])
        believed, smoothed = model.belief(), model.smooth()
        self.assertEqual((len(smoothed), smoothed[-1]), (13, model.belief()))
        self.assertLess(smoothed[6].variance, kalman().belief().variance)
        self.assertEqual((model.belief(), model.smooth()), (believed, smoothed))

    def test_a_copy_of_a_filter_goes_its_own_way(self) -> None:
        model = kalman()
        model.predict()
        other = deepcopy(model)
        for one in (model, other):
            one.predict()
            one.correct([3.0])
        self.assertEqual(model.smooth(), other.smooth())
        other.correct([1.0])
        self.assertNotEqual(model.belief(), other.belief())

    def test_invalid_move_does_not_append_a_phantom_step(self) -> None:
        model = ExtendedKalmanFilter(lambda state, action, dt: ([], [[1.0]]), lambda state: (state, [[1.0]]),
                                     mean=[1.0], covariance=[2.0], noise=[0.1], observation_noise=[1.0])
        before = model.belief()
        with self.assertRaisesRegex(ValueError, "state's size"):
            model.predict()
        self.assertEqual(model.smooth(), [before])

    def test_one_number_follows_the_textbook(self) -> None:
        single = KalmanFilter([[1.0]], [[1.0]], mean=[0.0], covariance=[1.0], noise=[0.5], observation_noise=[1.0])
        single.predict()
        found = single.correct([2.0])
        gain = 1.5 / 2.5
        belief = single.belief()
        self.assertAlmostEqual(belief.mean[0], 2.0 * gain)
        self.assertAlmostEqual(belief.variance[0], 1.5 * (1 - gain))
        self.assertAlmostEqual(found, -0.5 * (4.0 / 2.5 + log(2 * pi * 2.5)))

    def test_it_finds_a_speed_nobody_showed_it(self) -> None:
        generator, filter_ = Random(1), kalman()
        place, speed = 0.0, 0.7
        for _ in range(60):
            place += speed
            filter_.predict()
            filter_.correct([place + generator.gauss(0, 0.5)])
        self.assertAlmostEqual(filter_.belief().mean[1], 0.7, delta=0.3)

    def test_nothing_seen_makes_it_less_sure(self) -> None:
        filter_ = kalman()
        for step in range(10):
            filter_.predict()
            filter_.correct([float(step)])
        known = filter_.belief()
        unsure = []
        for observation in (None, [None], [float("nan")]):
            filter_.predict()
            self.assertEqual(filter_.correct(observation), 0.0)
            unsure.append(filter_.belief().variance[0])
        self.assertEqual(unsure, sorted(unsure))
        self.assertGreater(unsure[0], known.variance[0])
        self.assertAlmostEqual(filter_.belief().mean[0], known.mean[0] + 3 * known.mean[1], places=6)

    def test_two_sensors_are_weighed_by_their_noise(self) -> None:
        both = KalmanFilter([[1.0]], [[1.0], [1.0]], mean=[0.0], covariance=[1e6], noise=[0.0],
                            observation_noise=[1.0, 9.0])
        both.correct([0.0, 10.0])
        self.assertAlmostEqual(both.belief().mean[0], 1.0, places=4)
        linked = KalmanFilter([[1.0]], [[1.0], [1.0]], mean=[0.0], covariance=[1.0], noise=[0.0],
                              observation_noise=[[1.0, 0.5], [0.5, 1.0]])
        linked.correct([1.0, 1.0])
        self.assertAlmostEqual(linked.belief().variance[0], 1 / (1 + 4 / 3), places=9)

    def test_actions_push_and_steps_may_be_long(self) -> None:
        pushed = KalmanFilter(lambda dt: [[1.0, dt], [0.0, 1.0]], SEE, mean=[0.0, 1.0], covariance=[1.0, 1.0],
                              noise=[0.1, 0.1], observation_noise=[1.0], control=[[0.0], [1.0]])
        pushed.predict([2.0], dt=3.0)
        self.assertEqual(pushed.belief().mean, (3.0, 3.0))
        self.assertAlmostEqual(pushed.belief().variance[0], 1.0 + 9.0 + 0.3)

    def test_smoothing_uses_what_came_after(self) -> None:
        generator, errors = Random(7), [0.0, 0.0]
        filter_, places, filtered = kalman(), [], []
        place, speed = 0.0, 0.5
        for step in range(80):
            speed += generator.gauss(0, 0.2)
            place += speed
            places.append(place)
            filter_.predict()
            if step % 4 == 0:
                filter_.correct([place + generator.gauss(0, 0.5)])
            filtered.append(filter_.belief())
        smoothed = filter_.smooth()[1:]
        self.assertEqual(len(smoothed), 80)
        for place, own, later in zip(places, filtered, smoothed):
            errors[0] += (own.mean[0] - place) ** 2
            errors[1] += (later.mean[0] - place) ** 2
            self.assertLessEqual(later.variance[0], own.variance[0] + 1e-9)
        self.assertLess(errors[1], 0.5 * errors[0])
        self.assertAlmostEqual(smoothed[-1].mean[0], filtered[-1].mean[0], places=9)

    def test_smoothing_two_steps_is_the_joint_answer(self) -> None:
        """x1 ~ N(0, 1), x2 = x1 + N(0, 1), only x2 seen with noise 1: E[x1] is a third of what was seen."""
        filter_ = KalmanFilter([[1.0]], [[1.0]], mean=[0.0], covariance=[1.0], noise=[1.0], observation_noise=[1.0])
        filter_.predict()
        filter_.correct([3.0])
        first, second = filter_.smooth()
        self.assertAlmostEqual(first.mean[0], 1.0)
        self.assertAlmostEqual(second.mean[0], 2.0)
        self.assertAlmostEqual(first.variance[0], 1 - 1 / 3)

    def test_shapes_that_do_not_fit_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "covariance"):
            kalman(covariance=[1.0])
        with self.assertRaisesRegex(ValueError, "size"):
            kalman().correct([1.0, 2.0])


class ExtendedTests(unittest.TestCase):
    def test_it_finds_a_place_from_distances(self) -> None:
        towers = ((0.0, 0.0), (10.0, 0.0), (0.0, 10.0))

        def see(state: tuple[float, ...]) -> tuple[list[float], list[list[float]]]:
            distances, rows = [], []
            for x, y in towers:
                far = sqrt((state[0] - x) ** 2 + (state[1] - y) ** 2) + 1e-9
                distances.append(far)
                rows.append([(state[0] - x) / far, (state[1] - y) / far])
            return distances, rows

        estimator = ExtendedKalmanFilter(lambda state, action, dt: (state, [[1, 0], [0, 1]]), see, mean=[5.0, 5.0],
                                         covariance=[9.0, 9.0], noise=[0.001, 0.001], observation_noise=[0.1] * 3)
        generator = Random(3)
        for _ in range(40):
            estimator.predict()
            estimator.correct([value + generator.gauss(0, 0.3) for value in see((3.0, 7.0))[0]])
        self.assertAlmostEqual(estimator.belief().mean[0], 3.0, delta=0.2)
        self.assertAlmostEqual(estimator.belief().mean[1], 7.0, delta=0.2)


class CategoricalTests(unittest.TestCase):
    STAY, CHANCES = [[0.9, 0.1], [0.2, 0.8]], [[0.7, 0.3], [0.1, 0.9]]

    def test_elapsed_steps_match_individual_transitions(self) -> None:
        moves = {"wait": self.STAY, "swap": [[0, 1], [1, 0]]}
        filter_, single = (CategoricalFilter(moves, self.CHANCES, prior=[0.9, 0.1]) for _ in range(2))
        for action, steps in (("wait", 0), ("wait", 3), ("swap", 1), ("wait", 4), ("wait", 4097)):
            for _ in range(steps):
                single.predict(action)
            filter_.predict(action, float(steps))
            self.assertEqual(filter_.belief(), single.belief())
        filter_.reset()
        filter_.predict("swap")
        self.assertEqual(filter_.belief().probabilities, (0.1, 0.9))

    def test_bayes_rule(self) -> None:
        filter_ = CategoricalFilter(self.STAY, self.CHANCES, prior=[0.5, 0.5])
        filter_.predict()
        found = filter_.correct(0)
        self.assertAlmostEqual(found, log(0.55 * 0.7 + 0.45 * 0.1))
        self.assertAlmostEqual(filter_.belief().probabilities[0], 0.55 * 0.7 / (0.55 * 0.7 + 0.45 * 0.1))

    def test_not_seeing_is_not_the_same_as_seeing_nothing(self) -> None:
        filter_ = CategoricalFilter(self.STAY, self.CHANCES, prior=[0.9, 0.1])
        before = filter_.entropy()
        filter_.correct(None)
        self.assertEqual(filter_.entropy(), before)
        for _ in range(50):
            filter_.predict()
        self.assertAlmostEqual(filter_.belief().probabilities[0], 2 / 3, places=6)
        with self.assertRaisesRegex(ValueError, "no situation"):
            CategoricalFilter(self.STAY, [[1.0, 0.0], [1.0, 0.0]]).correct(1)

    def test_what_is_seen_may_depend_on_the_action(self) -> None:
        filter_ = CategoricalFilter([[1, 0], [0, 1]], {"look": [[0.9, 0.1], [0.1, 0.9]], "wait": [[0.5, 0.5]] * 2})
        filter_.predict("wait")
        filter_.correct(0)
        self.assertEqual(filter_.belief().probabilities, (0.5, 0.5))
        filter_.predict("look")
        filter_.correct(0)
        self.assertAlmostEqual(filter_.belief().probabilities[0], 0.9)

    def test_after_a_reset_one_sees_as_at_first(self) -> None:
        filter_ = CategoricalFilter(self.STAY, {None: self.CHANCES, "look": [[1.0], [1.0]]}, prior=[0.5, 0.5])
        first = filter_.correct(1)
        filter_.predict("look")
        with self.assertRaisesRegex(IndexError, "no observation 1"):
            filter_.correct(1)
        with self.assertRaises(IndexError):
            filter_.correct(-2)
        self.assertEqual(filter_.correct(-1), 0.0)
        filter_.reset()
        self.assertEqual(filter_.correct(-1), first)

    def test_buffers_of_another_type_are_refused(self) -> None:
        model = CategoricalFilter(self.STAY, self.CHANCES)
        for codes, rows in ((array("Q", [1, 0]), array("d", bytes(32))), (array("I", [1, 0]), array("f", bytes(16)))):
            with self.assertRaisesRegex(TypeError, "type"):
                model.smooth_into(codes, rows)
        rows = array("d", bytes(32))
        model.smooth_into(memoryview(array("I", [1, 0])), memoryview(rows))
        self.assertEqual(rows.tolist(), [value for row in model.smooth([0, None]) for value in row])

    def test_smoothing_uses_the_arriving_action_and_retains_the_filtered_endpoint(self) -> None:
        from itertools import product

        moves = {None: self.STAY, "flip": [[0.0, 1.0], [1.0, 0.0]]}
        sensors = {None: self.CHANCES, "look": [[0.4, 0.5, 0.1], [0.1, 0.2, 0.7]]}
        model = CategoricalFilter(moves, sensors)
        actions = ["flip", "flip", "other", "look"]
        seen = [0, None, 1, -1]
        weights = [[0.0, 0.0] for _ in seen]
        for path in product(range(2), repeat=len(seen)):
            weight = 0.5
            for step, state in enumerate(path):
                if step:
                    weight *= moves.get(actions[step], self.STAY)[path[step - 1]][state]
                if seen[step] is not None:
                    weight *= sensors.get(actions[step], self.CHANCES)[state][seen[step]]
            for row, state in zip(weights, path):
                row[state] += weight
        result = model.smooth(iter(seen), iter(actions))
        self.assertEqual(len(result), len(seen))
        for row, exact in zip(result, weights):
            self.assertAlmostEqual(row[0], exact[0] / sum(exact), places=12)
        self.assertAlmostEqual(model.belief().probabilities[0], result[-1][0], places=12)
        model.correct(2)
        self.assertEqual(model.smooth([]), [])
        self.assertEqual(model.belief().probabilities, (0.5, 0.5))
        self.assertEqual(model.smooth(seen, actions), result)

    def test_packed_smoothing_reuses_storage_and_switches_sensors(self) -> None:
        from array import array

        model = CategoricalFilter(self.STAY, {"a": self.CHANCES, "b": self.CHANCES[::-1]})
        rows = array("d", [-1.0]) * 8
        codes = array("I", [1, 0, 2, 1])
        for action in ("a", "b", "b"):
            expected = model.smooth([0, None, 1, 0], [action] * 4)
            endpoint = model.belief()
            model.smooth_into(codes, rows, action=action)
            self.assertEqual(list(rows), [value for row in expected for value in row])
            self.assertEqual(model.belief(), endpoint)
        before = rows[:]
        codes[-1] = 3
        with self.assertRaises(ValueError):
            model.smooth_into(codes, rows, action="a")
        self.assertEqual(rows, before)
        with self.assertRaises(ValueError):
            model.smooth_into(codes, rows[:-1], action="a")

    def test_smoothing_rejects_invalid_sequences(self) -> None:
        model = CategoricalFilter(self.STAY, [[1.0, 0.0], [1.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "one action"):
            model.smooth([0, 1], [None])
        with self.assertRaisesRegex(ValueError, "no situation"):
            model.smooth([0, 1])
        with self.assertRaises(IndexError):
            model.smooth([-3])
        self.assertEqual(model.smooth([None]), [(0.5, 0.5)])

    def test_an_action_needs_a_table_only_where_something_was_seen(self) -> None:
        model = CategoricalFilter(self.STAY, {"look": self.CHANCES})
        rows = model.smooth([0, None, 1], ["look", "wait", "look"])
        whole = CategoricalFilter(self.STAY, self.CHANCES)
        self.assertEqual(rows, whole.smooth([0, None, 1]))
        with self.assertRaises(IndexError):
            model.smooth([0, 0], ["look", "wait"])
        self.assertEqual(model.belief().probabilities, (0.5, 0.5))

    def test_smoothing_weighs_every_path(self) -> None:
        seen = [0, None, 1, 1]
        filter_ = CategoricalFilter(self.STAY, self.CHANCES, prior=[0.6, 0.4])
        smoothed = filter_.smooth(seen)
        weights = [[0.0, 0.0] for _ in seen]
        for path in range(16):
            states = [path >> step & 1 for step in range(4)]
            weight = [0.6, 0.4][states[0]]
            for step, state in enumerate(states):
                if step:
                    weight *= self.STAY[states[step - 1]][state]
                if seen[step] is not None:
                    weight *= self.CHANCES[state][seen[step]]
            for step, state in enumerate(states):
                weights[step][state] += weight
        for own, exact in zip(smoothed, weights):
            self.assertAlmostEqual(own[0], exact[0] / sum(exact), places=9)


class MixtureTests(unittest.TestCase):
    def test_switch_divides_outgoing_trust_with_scalar_rounding(self) -> None:
        members = [CategoricalFilter([[1]], [[1]]) for _ in range(4)]
        mixture = MixtureEstimator(members, prior=[1, 0, 0, 0], switch=0.0123)
        mixture.predict()
        self.assertEqual(mixture.trust, (1 - 0.0123,) + (0.0123 / 3,) * 3)

    def test_switch_reactivates_an_estimator_with_zero_trust(self) -> None:
        first = CategoricalFilter([[1]], [[0.25, 0.75]])
        second = CategoricalFilter([[1]], [[0.75, 0.25]])
        mixture = MixtureEstimator([first, second], prior=[1, 0], switch=0.25)
        mixture.predict()
        self.assertEqual(mixture.trust, (0.75, 0.25))
        self.assertAlmostEqual(mixture.correct(0), log(0.375))
        for weight in mixture.trust:
            self.assertAlmostEqual(weight, 0.5)
        with self.assertRaisesRegex(ValueError, "prior"):
            MixtureEstimator([first, second], prior=[1])

    def test_what_an_estimator_raises_ends_the_call(self) -> None:
        class Broken(CategoricalFilter):
            def correct(self, observation: object) -> float:
                raise KeyError("broken")

        first, last = CategoricalFilter([[1]], [[0.25, 0.75]]), CategoricalFilter([[1]], [[0.75, 0.25]])
        mixture = MixtureEstimator([first, Broken([[1]], [[1]]), last], switch=0.25)
        with self.assertRaisesRegex(KeyError, "broken"):
            mixture.correct(0)
        self.assertEqual(mixture.trust, (1 / 3,) * 3)
        mixture.estimators.pop()
        for call in (mixture.predict, lambda: mixture.correct(0)):
            with self.assertRaisesRegex(ValueError, "needs a trust weight"):
                call()

    def test_the_estimator_that_expects_what_comes_is_trusted(self) -> None:
        still, moving = (KalmanFilter([[1.0]], [[1.0]], mean=[0.0], covariance=[0.1], noise=[0.01],
                                      observation_noise=[0.1], control=[[push]]) for push in (0.0, 1.0))
        mixture = MixtureEstimator([still, moving], switch=0.01)
        place = 0.0
        for _ in range(5):
            place += 1.0
            mixture.predict([1.0])
            mixture.correct([place])
        self.assertGreater(mixture.trust[1], 0.9)
        self.assertAlmostEqual(mixture.belief().mean[0], place, delta=0.2)
        mixture.predict([1.0])
        self.assertGreater(mixture.belief().variance[0], moving.belief().variance[0])


if __name__ == "__main__":
    unittest.main()

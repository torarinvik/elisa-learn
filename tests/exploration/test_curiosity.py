"""Curiosity is for what can be learned: every source of it must grow tired of noise."""

from __future__ import annotations

from array import array
from copy import copy, deepcopy
from math import exp, log
from pathlib import Path
from pickle import dumps
from random import Random
from tempfile import TemporaryDirectory
from typing import Any
import unittest

from elisa_learn.estimation import CategoricalFilter
from elisa_learn.exploration import (ExplorationRate, IntrinsicReward, LearningProgress,
                                                  expected_information, gaussian_information, plan_information)


class ProgressTests(unittest.TestCase):
    def test_falling_errors_are_progress_and_steady_ones_are_not(self) -> None:
        progress, generator = LearningProgress(), Random(1)
        for step in range(400):
            progress.observe(exp(-step / 100) + generator.gauss(0, 0.05), "new")
            progress.observe(0.05 + generator.gauss(0, 0.05), "known")
        self.assertGreater(progress.progress("new"), 0.01)
        self.assertEqual(progress.progress("known"), 0.0)
        self.assertEqual(progress.verdict("new", low=0.1), "learn")
        self.assertEqual(progress.verdict("known", low=0.1), "preserve")
        self.assertEqual(progress.verdict("unseen", low=0.1), "learn")
        self.assertIsNone(progress.error("unseen"))
        self.assertAlmostEqual(progress.noise("known"), 0.05, delta=0.02)

    def test_a_noisy_screen_makes_no_progress(self) -> None:
        progress, generator, total = LearningProgress(), Random(2), 0.0
        for _ in range(3000):
            total += progress.observe(abs(generator.gauss(0, 1)))
        self.assertLess(total / 3000, 0.005)
        self.assertEqual(progress.verdict(low=0.1), "doubt")

    def test_many_errors_at_once_are_the_same(self) -> None:
        generator = Random(3)
        errors = [generator.random() for _ in range(50)]
        one, many = LearningProgress(), LearningProgress()
        for error in errors:
            one.observe(error)
        many.observe(errors)
        self.assertAlmostEqual(one.error(), many.error(), places=6)
        self.assertEqual(many.count(), 50)

    def test_a_record_belongs_to_one_object(self) -> None:
        for copied in (copy, deepcopy, dumps):
            with self.assertRaisesRegex(TypeError, "neither copied nor pickled"):
                copied(LearningProgress()._handle)

    def test_getting_worse_is_no_progress(self) -> None:
        progress = LearningProgress()
        progress.observe([step / 100 for step in range(100)])
        self.assertEqual(progress.progress(), 0.0)


class NoisyScreenTests(unittest.TestCase):
    """One room has something to learn and the other shows static."""

    def reward(self, name: str) -> dict[str, float]:
        curious, generator = IntrinsicReward(**{name: 1.0}), Random(4)
        earned = {"lesson": 0.0, "static": 0.0}
        mind = CategoricalFilter([[1, 0], [0, 1]], {"lesson": [[0.6, 0.4], [0.4, 0.6]], "static": [[0.5, 0.5]] * 2})
        for step in range(300):
            for room in earned:
                skill = exp(-step / 150)
                error = skill + generator.gauss(0, 0.02) if room == "lesson" else abs(generator.gauss(0, 1))
                blind = error + 0.5 if room == "lesson" else abs(generator.gauss(0, 1))
                success = generator.random() > skill if room == "lesson" else generator.random() > 0.5
                before = mind.entropy()
                mind.predict(room)
                mind.correct(int(generator.random() < (0.4 if room == "lesson" else 0.5)))
                earned[room] += curious.reward(room, error=error, success=float(success), blind_error=blind,
                                               entropy=(before, mind.entropy()))
        return earned

    def test_what_can_be_learned_pays_more_than_static(self) -> None:
        for name in ("learning", "competence", "information", "controllability"):
            with self.subTest(source=name):
                earned = self.reward(name)
                self.assertGreater(earned["lesson"], 0.1)
                self.assertLess(max(0.0, earned["static"]), 0.2 * earned["lesson"])

    def test_static_soon_stops_being_new(self) -> None:
        curious = IntrinsicReward(novelty=1.0)
        rewards = [curious.reward("static") for _ in range(400)]
        self.assertEqual(rewards[0], 1.0)
        self.assertLess(rewards[-1], 0.06)

    def test_practice_that_helps_elsewhere_pays(self) -> None:
        curious, generator = IntrinsicReward(transfer=1.0), Random(6)
        earned = {"scales": 0.0, "static": 0.0}
        for phase in earned:
            for step in range(400):
                helped = exp(-step / 100) if phase == "scales" else exp(-4)
                curious.progress.observe(helped + generator.gauss(0, 0.02), "songs")
                earned[phase] += curious.reward(phase, error=abs(generator.gauss(0, 1)))
        self.assertGreater(earned["scales"], 4.0 * earned["static"])

    def test_sources_are_kept_apart(self) -> None:
        curious = IntrinsicReward(novelty=2.0, information=1.0)
        total = curious.reward("here", entropy=(1.0, 0.25))
        self.assertEqual(curious.latest, dict.fromkeys(IntrinsicReward.SOURCES, 0.0) | {"novelty": 2.0, "information": 0.75})
        self.assertEqual(total, 2.75)
        curious.reward("here", entropy=(0.25, 0.5))
        self.assertAlmostEqual(curious.totals["information"], 0.5)
        weights: dict[str, Any]
        for weights in ({}, {"boredom": 1.0}):
            with self.assertRaisesRegex(ValueError, "learning, competence"):
                IntrinsicReward(**weights)

    def test_native_rewards_share_all_sources_and_progress_across_contexts(self) -> None:
        weights = {name: (index + 1) / 7 for index, name in enumerate(IntrinsicReward.SOURCES)}

        def policy() -> IntrinsicReward:
            return IntrinsicReward(progress=LearningProgress(quick=.2, slow=.03, confidence=.5), **weights)

        native, reference = policy(), policy()
        size = 128
        errors = array("d", (1. / (i + 1) for i in range(size)))
        successes = array("d", (i / size for i in range(size)))
        blind = array("d", [1.1]) * size
        output = array("d", [0.]) * size
        for key in ("first", "second", "first"):
            expected = [reference.reward(key, error=e, success=s, entropy=(s, e), blind_error=b)
                        for e, s, b in zip(errors, successes, blind, strict=True)]
            native.reward_into(output, key, errors=errors, successes=successes,
                               entropy=(successes, errors), blind_errors=blind)
            for actual, target in zip(output, expected, strict=True):
                self.assertAlmostEqual(actual, target, places=12)
            self.assertEqual(native.progress.count(key), reference.progress.count(key))
            for name in weights:
                self.assertAlmostEqual(native.latest[name], reference.latest[name], places=12)
                self.assertAlmostEqual(native.totals[name], reference.totals[name], places=10)
            self.assertAlmostEqual(native.reward(key, error=.2), reference.reward(key, error=.2), places=12)

    def test_batch_respects_weight_order_and_shared_progress(self) -> None:
        output = array("d", [0.])
        for names in (("transfer", "novelty"), tuple(reversed(IntrinsicReward.SOURCES)), IntrinsicReward.SOURCES):
            progress = LearningProgress(confidence=0.)
            progress.observe(array("f", [1.] * 40 + [0.] * 10), "outside")
            gain = progress.progress("outside")
            self.assertGreater(gain, 0.)
            policy = IntrinsicReward(progress=progress, **dict.fromkeys(names, 1.))
            policy.reward_into(output, "here")
            self.assertEqual(policy.weights, {name: float(name in names) for name in IntrinsicReward.SOURCES})
            self.assertAlmostEqual(output[0], gain + 1.)
            progress.observe(array("f", [1.] * 50), "outside")
            policy.reward_into(output, "here")
            later = progress.progress("outside")
            self.assertNotEqual(later, gain)
            self.assertAlmostEqual(policy.latest["transfer"], later)
            self.assertAlmostEqual(policy.totals["transfer"], gain + later)

    def test_rewards_go_on_from_a_file(self) -> None:
        curious, generator = IntrinsicReward(learning=1.0, transfer=0.5, novelty=0.1), Random(9)
        for step in range(90):
            curious.reward(("room", step % 3), error=generator.random() / (1 + step))
        with TemporaryDirectory() as folder:
            curious.save(Path(folder, "curious"))
            curious.progress.save(Path(folder, "progress"))
            progress = LearningProgress.load(Path(folder, "progress"), curious.progress.keys)
            other = IntrinsicReward.load(Path(folder, "curious"), progress=progress)
            with self.assertRaisesRegex(ValueError, "more contexts"):
                LearningProgress.load(Path(folder, "progress"), ["one"])
            with self.assertRaises(ValueError):
                LearningProgress.load(Path(folder, "curious"), curious.progress.keys)
            with self.assertRaises(OSError):
                LearningProgress.load(Path(folder, "nowhere"), ())
        self.assertEqual(list(progress), list(curious.progress))
        for step in range(60):
            error = generator.random() / 100
            self.assertEqual(other.reward(("room", step % 4), error=error), curious.reward(("room", step % 4), error=error))
        self.assertEqual((other.totals, other.weights), (curious.totals, curious.weights))

    def test_a_blind_error_needs_the_error_it_is_compared_with(self) -> None:
        with self.assertRaisesRegex(ValueError, "beside blind errors"):
            IntrinsicReward(controllability=1.0).reward(blind_error=1.0)

    def test_native_reward_validates_before_visiting_or_learning(self) -> None:
        policy = IntrinsicReward(novelty=1., learning=2.)
        output = array("d", [8., 9.])
        policy.reward_into(array("d"))
        for options in (dict(errors=[1.]), dict(entropy=([1., 2.], [])), dict(successes=[1.])):
            with self.assertRaises(ValueError):
                policy.reward_into(output, **(dict(errors=[1., 2.]) | options))
        with self.assertRaises(ValueError):
            policy.reward_into(output, errors=output)
        self.assertEqual(list(output), [8., 9.])
        self.assertEqual(policy.latest, dict.fromkeys(IntrinsicReward.SOURCES, 0.0))
        self.assertEqual(list(policy.progress), [])
        policy.reward_into(output)
        self.assertAlmostEqual(output[0], 1.)
        self.assertAlmostEqual(output[1], 2. ** -.5)
        self.assertEqual(list(policy.progress), [])


class InformationTests(unittest.TestCase):
    LOOK, STATIC = [[0.9, 0.1], [0.1, 0.9]], [[0.5, 0.5], [0.5, 0.5]]

    def test_only_what_depends_on_the_situation_tells(self) -> None:
        look, static = expected_information([0.5, 0.5], [self.LOOK, self.STATIC])
        self.assertAlmostEqual(look, log(2) + 0.9 * log(0.9) + 0.1 * log(0.1))
        self.assertAlmostEqual(static, 0.0)
        self.assertAlmostEqual(expected_information([1.0, 0.0], [self.LOOK])[0], 0.0)

    def test_planning_ahead_finds_what_one_step_misses(self) -> None:
        """Walking to the window shows nothing itself, but from there one can look."""
        # The situation is where one stands (door or window) and the weather outside.
        blind, belief = [[0.5, 0.5]] * 4, [0.5, 0.5, 0.0, 0.0]
        look = [[0.5, 0.5], [0.5, 0.5], [0.95, 0.05], [0.05, 0.95]]
        stay = [[float(a == b) for b in range(4)] for a in range(4)]
        walk = [[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]
        for steps in (1, 2):
            walking, looking = plan_information(belief, [blind, look], steps=steps, transitions=[walk, stay])
            if steps == 1:
                self.assertAlmostEqual(walking, looking)
            else:
                self.assertGreater(walking, looking + 0.3)
        self.assertEqual(plan_information([0.5, 0.5], [self.LOOK], steps=1),
                         expected_information([0.5, 0.5], [self.LOOK]))

    def test_two_looks_tell_more_than_one_but_less_than_twice(self) -> None:
        one, = plan_information([0.5, 0.5], [self.LOOK], steps=1)
        two, = plan_information([0.5, 0.5], [self.LOOK], steps=2)
        self.assertGreater(two, one)
        self.assertLess(two, 2 * one)

    def test_noise_hides_what_numbers_tell(self) -> None:
        self.assertAlmostEqual(gaussian_information([1.0], [1.0]), 0.5 * log(2))
        self.assertGreater(gaussian_information([1.0], [0.1]), gaussian_information([1.0], [10.0]))
        self.assertEqual(gaussian_information([1e-20], [1.0]), 5e-21)
        for variance, noise in (([1.0], [1.0, 1.0]), ([1.0], [0.0]), ([-0.5], [1.0]), ([float("nan")], [1.0])):
            with self.assertRaisesRegex(ValueError, "above 0"):
                gaussian_information(variance, noise)
        with self.assertRaisesRegex(ValueError, "every outcome"):
            expected_information([0.5, 0.5], [[[1.0]]])


class RateTests(unittest.TestCase):
    def test_batches_continue_after_changes_progress_and_interactive_steps(self) -> None:
        uncertainty = array("d", [-1., .4, 1.2, .5, .3, .7, .8, .2, 1.])
        progress = array("d", [0., .1, .1, 0., 0., 0., .1, 0., 0.])
        changed = bytes([0, 0, 1, 0, 0, 0, 0, 1, 0])
        for patience in (0, 1, 3):
            reference = ExplorationRate(patience=patience)
            policy = ExplorationRate(patience=patience)
            expected = [reference.update(u, progress=p, changed=c)
                        for u, p, c in zip(uncertainty, progress, changed, strict=True)]
            actual = array("d", [0.]) * len(expected)
            for span in (slice(0, 4), slice(4, 4), slice(4, 9)):
                policy.update_into(uncertainty[span], memoryview(actual)[span],
                                   progress=progress[span], changed=changed[span])
            whole = array("d", [0.]) * len(expected)
            ExplorationRate(patience=patience).update_into(uncertainty, whole, progress=progress, changed=changed)
            self.assertEqual(actual, whole)
            # Native multiply-adds may round once where Python rounds twice.
            for rate, target in zip(actual, expected, strict=True):
                self.assertAlmostEqual(rate, target, delta=2e-16)
            self.assertAlmostEqual(policy.update(.6), reference.update(.6), delta=2e-16)
            policy.update_into([.5], memoryview(actual)[:1])
            self.assertAlmostEqual(actual[0], reference.update(.5), delta=2e-16)

    def test_invalid_batch_does_not_spend_patience_or_write_rates(self) -> None:
        policy = ExplorationRate(patience=2)
        rates = array("d", [9., 9.])
        options: dict[str, Any]
        for options in (dict(progress=[.5]), dict(changed=b"x")):
            with self.assertRaises(ValueError):
                policy.update_into([.2, .3], rates, **options)
            self.assertEqual(list(rates), [9., 9.])
        self.assertEqual(policy.update(1.), .5)

    def test_mix_updates_before_each_row_and_continues_the_same_trajectory(self) -> None:
        for actions in (1, 2, 7, 32):
            reference, policy = ExplorationRate(patience=2), ExplorationRate(patience=2)
            observations = array("d", [.1, .5, .2, 1., .1])
            progress = array("d", [0., 0., 1., 0., 0.])
            changed = bytes([0, 0, 0, 1, 0])
            rows = array("d", (float(i % actions == 0) for i in range(actions * len(observations))))
            output = array("d", [0.]) * len(rows)
            policy.mix_into(rows, actions, observations, output, progress=progress, changed=changed)
            for i, value in enumerate(observations):
                reference.update(value, progress=progress[i], changed=changed[i])
                span = slice(i * actions, (i + 1) * actions)
                self.assertAlmostEqual(sum(output[span]), 1.)
                for actual, expected in zip(output[span], reference.mixed(rows[span]), strict=True):
                    self.assertAlmostEqual(actual, expected, delta=2e-16)
            self.assertAlmostEqual(policy.update(.7), reference.update(.7), delta=2e-16)

    def test_invalid_action_rows_and_aliases_preserve_output_and_patience(self) -> None:
        policy = ExplorationRate(patience=2)
        output = array("d", [4., 5.])
        for actions, rows in ((0, [1., 0.]), (1, [1., 0.]), (2, [1.]), (2, output)):
            with self.assertRaises(ValueError):
                policy.mix_into(rows, actions, [.2], output)
            self.assertEqual(list(output), [4., 5.])
        self.assertEqual(policy.update(1.), .5)

    def test_it_falls_where_uncertainty_will_not(self) -> None:
        rate = ExplorationRate()
        noisy = [rate.update(1.0) for _ in range(300)]
        self.assertGreater(noisy[50], 0.4)
        self.assertLess(noisy[-1], 0.03)
        self.assertGreater(rate.update(1.0, changed=True), 0.4)

    def test_it_stays_up_while_learning_goes_on(self) -> None:
        rate = ExplorationRate()
        for step in range(300):
            found = rate.update(1.0, progress=0.1)
        self.assertGreater(found, 0.4)
        for step in range(100):
            found = rate.update(0.0, progress=0.1)
        self.assertLess(found, 0.03)
        self.assertAlmostEqual(sum(rate.mixed([1.0, 0.0])), 1.0)


if __name__ == "__main__":
    unittest.main()

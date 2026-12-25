"""How far to trust an error, and whether things have changed."""

from __future__ import annotations

from array import array
from copy import copy as shallow, deepcopy
from pathlib import Path
import pickle
from random import Random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import SuccessorPredictor
from elisa_learn.estimation import (Calibration, CategoricalFilter, ChangeDetector, KalmanFilter, MixtureEstimator, NoiseEstimate,
                                    ParticleFilter, ParticleWalk, UncertaintyReport, disagreement)
from elisa_learn._handles import done
from elisa_learn._library_calls import lend, quick
from elisa_learn.estimation._saved import named
from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Device, Dynamics
    from elisa_learn.estimation import Change

TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}


class NoiseTests(unittest.TestCase):
    def test_running_estimates_match_the_sample(self) -> None:
        generator = Random(1)
        rows = [[generator.gauss(1, 2), generator.gauss(-3, 0.5)] for _ in range(50)]
        noise = NoiseEstimate(2, rate=0.001)
        for row in rows[:20]:
            noise.observe(row)
        noise.observe(array("f", [value for row in rows[20:] for value in row]))
        for feature in range(2):
            values = [row[feature] for row in rows]
            mean = sum(values) / 50
            self.assertAlmostEqual(noise.mean[feature], mean, places=5)
            self.assertAlmostEqual(noise.variance[feature], sum((v - mean) ** 2 for v in values) / 50, places=5)

    def test_old_values_are_forgotten_and_missing_ones_skipped(self) -> None:
        noise = NoiseEstimate(1, rate=0.1)
        noise.observe([0.0] * 100 + [5.0] * 100 + [float("nan")])
        self.assertAlmostEqual(noise.mean[0], 5.0, places=3)
        self.assertEqual(noise.count[0], 200)

    def test_precision_trusts_quiet_features_more(self) -> None:
        noise = NoiseEstimate(2)
        noise.observe([1.0, 0.1, -1.0, -0.1] * 10)
        trust = noise.precision(floor=0.01)
        self.assertAlmostEqual(sum(trust), 2.0, places=5)
        self.assertAlmostEqual(trust[1] / trust[0], 1.01 / 0.02, places=2)
        self.assertAlmostEqual(noise.precision(floor=0.01, even=False)[1], 50.0, places=3)
        with self.assertRaises(ValueError):
            noise.precision(floor=0.0)
        with self.assertRaises(ValueError):
            noise.observe([1.0])


class CheckpointTests(unittest.TestCase):
    """What is saved and loaded goes on as if it had never stopped."""

    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "kept"
        self.values = array("f", (Random(8).gauss(0, 1) for _ in range(300)))

    def test_a_noise_estimate(self) -> None:
        noise = NoiseEstimate(3, rate=0.25)
        noise.observe(self.values)
        noise.save(self.path)
        again = NoiseEstimate.load(self.path)
        for one in (noise, again):
            one.observe(self.values[:30])
        self.assertEqual((again.rate, again.mean, again.variance, again.count), (noise.rate, noise.mean, noise.variance, noise.count))

    def test_deep_copies_of_what_watches_go_their_own_way(self) -> None:
        noise, detector = NoiseEstimate(3, rate=0.25), ChangeDetector(3, slack=0.6)
        for one in (noise, detector):
            one.observe(self.values)
        for made in (deepcopy, lambda one: pickle.loads(pickle.dumps(one))):
            apart, watching = made(noise), made(detector)
            self.assertEqual((apart.rate, apart.mean, apart.count), (noise.rate, noise.mean, noise.count))
            before = noise.mean
            self.assertEqual((watching.observe([9.0] * 30), watching.usual == detector.usual), (deepcopy(detector).observe([9.0] * 30), False))
            apart.observe(self.values[:30])
            self.assertEqual(noise.mean, before)
        same = shallow(noise)
        same.observe(self.values[:30])
        self.assertEqual(same.mean, noise.mean)

    def test_a_rate_that_cannot_be_is_refused(self) -> None:
        noise = NoiseEstimate(1, rate=0.5)
        for rate in (-0.1, 1.5, float("nan")):
            with self.assertRaisesRegex(ValueError, "rate"):
                noise.rate = rate
        noise.rate = 0.0
        noise.observe([1.0, 2.0, 6.0])
        self.assertEqual((noise.rate, list(noise.mean)), (0.0, [3.0]))

    def test_a_change_detector(self) -> None:
        detector = ChangeDetector(2, slack=0.6, limit=12.0)
        # Numbers that always stray alike are usual for sure.
        detector.observe([0.5, -0.5, -0.5, 0.5] * 100)
        detector.save(self.path)
        again = ChangeDetector.load(self.path)
        moved = [0.5, 3.5, -0.5, 4.5] * 20
        found = detector.observe(moved)
        self.assertEqual(found.features, {1: "size"})
        self.assertEqual((again.observe(moved), again.usual), (found, detector.usual))

    def test_a_calibration(self) -> None:
        calibration = Calibration(rate=0.05)
        calibration.observe(1.0, 3.0)
        calibration.save(self.path)
        again = Calibration.load(self.path)
        for one in (calibration, again):
            one.observe(2.0, 1.0)
        self.assertEqual((again.scale, again.coverage, again.count, again.rate),
                         (calibration.scale, calibration.coverage, 2, 0.05))

    def test_a_report_of_uncertainty(self) -> None:
        report = UncertaintyReport(rate=0.05)
        report.set("sensor", 0.5)
        report.learned("sensor", 2.0)
        report.set("context", 0.0)
        report.save(self.path)
        again = UncertaintyReport.load(self.path)
        self.assertEqual(again.report(), report.report())
        for one in (report, again):
            one.set("sensor", 2.0)
            one.learned("sensor", 1.0)
        self.assertEqual((again.report(), again["state"]), (report.report(), None))
        with self.assertRaises(ValueError):
            Calibration.load(self.path)

    def test_a_track(self) -> None:
        def model(size: int = 2) -> KalmanFilter:
            return KalmanFilter([[1.0, 1.0], [0.0, 1.0]] if size == 2 else [[1.0]], [[1.0, 0.0][:size]], mean=[0.0] * size,
                                covariance=[4.0] * size, noise=[0.01] * size, observation_noise=[0.25])

        followed, again = model(), model()
        for value in self.values[:20]:
            followed.predict()
            followed.correct([value])
        followed.save(self.path)
        again.restore(self.path)
        for one in (followed, again):
            one.predict()
            one.correct([0.5])
        self.assertEqual((again.belief(), again.smooth()), (followed.belief(), followed.smooth()))
        for one in (followed, again):
            one.reset()
        self.assertEqual(again.belief(), followed.belief())
        other = model(1)
        with self.assertRaisesRegex(ValueError, "2 numbers"):
            other.restore(self.path)
        self.assertEqual(other.belief().mean, (0.0,))

    def test_situations(self) -> None:
        def model(size: int = 2) -> CategoricalFilter:
            still = [[float(row == column) for column in range(size)] for row in range(size)]
            chances = [[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]][:size]
            return CategoricalFilter({None: still, "go": still[::-1]}, {"look": chances, "go": [row[::-1] for row in chances]})

        followed, again = model(), model()
        followed.predict("look")
        followed.correct(0)
        followed.predict("go")
        followed.save(self.path)
        again.restore(self.path)
        self.assertEqual(again.belief(), followed.belief())
        # What can be seen still follows from the action before the file was written.
        self.assertEqual((again.correct(1), again.belief()), (followed.correct(1), followed.belief()))
        other = model(3)
        with self.assertRaisesRegex(ValueError, "2 situations"):
            other.restore(self.path)
        self.assertEqual(other.belief().probabilities, (1 / 3,) * 3)
        plain = CategoricalFilter([[1.0, 0.0], [0.0, 1.0]], [[0.9, 0.1], [0.2, 0.8]])
        with self.assertRaisesRegex(ValueError, "other tables"):
            plain.restore(self.path)

    def test_the_trust_of_a_mixture(self) -> None:
        def mixture(count: int = 2) -> MixtureEstimator:
            return MixtureEstimator([KalmanFilter([[1.0]], [[1.0]], mean=[float(place)], covariance=[1.0], noise=[0.01],
                                                  observation_noise=[0.25]) for place in range(count)], switch=0.125)

        followed, again = mixture(), mixture()
        followed.predict()
        followed.correct([1.5])
        followed.save_trust(self.path)
        again.restore_trust(self.path)
        self.assertEqual(again.trust, followed.trust)
        self.assertNotEqual(again.trust, (0.5, 0.5))
        other = mixture(3)
        with self.assertRaisesRegex(ValueError, "2 estimators"):
            other.restore_trust(self.path)
        self.assertEqual(other.trust, (1 / 3,) * 3)
        # With the estimators saved too, the whole mixture goes on as if it had never stopped.
        for estimator, copy in zip(followed.estimators, again.estimators):
            assert isinstance(estimator, KalmanFilter) and isinstance(copy, KalmanFilter)
            estimator.save(self.path)
            copy.restore(self.path)
        for one in (followed, again):
            one.predict()
        self.assertEqual((again.correct([1.0]), again.trust, again.belief()),
                         (followed.correct([1.0]), followed.trust, followed.belief()))

    def test_guesses(self) -> None:
        def cloud(count: int = 4) -> ParticleFilter:
            return ParticleFilter([(place, -place) for place in range(count)], lambda guess, *_: guess,
                                  lambda reading, guess: -(reading - guess[0])**2, renew=0.0)

        followed, again = cloud(), cloud()
        followed.correct(1.0)
        followed.save(self.path)
        again.restore(self.path)
        self.assertEqual(again.guesses, followed.guesses)
        self.assertEqual((again.correct(2.0), again.guesses), (followed.correct(2.0), followed.guesses))
        with self.assertRaisesRegex(ValueError, "4 guesses"):
            cloud(3).restore(self.path)
        # A file from before a cloud kept its settings has the guesses and the weights alone.
        states, weights = zip(*followed.guesses)
        flat = array("d", (value for state in states for value in state))
        done(quick("particle_save")(*lend(flat), *lend(array("d", weights)), named(self.path)))
        old = cloud()
        old.restore(self.path)
        self.assertEqual(old.guesses, followed.guesses)
        with self.assertRaises(ValueError):
            cloud(3).restore(self.path)
        walk, other = ParticleWalk([0.0, 1.0], variance=1.0), ParticleWalk([5.0, 6.0], variance=1.0)
        walk.filter_into(array("d", [0.5, 0.25]), array("d", [1.0]), array("d", [0.5]), array("d", [0.0]))
        walk.save(self.path)
        other.restore(self.path)
        self.assertEqual(other.guesses, walk.guesses)

    def test_guesses_go_on_with_the_same_random_numbers(self) -> None:
        followed, again = (ParticleFilter([[0.0]] * 20, lambda guess, action, dt, random: [guess[0] + random.gauss(0, 1)],
                                          lambda reading, guess: -(reading - guess[0])**2, seed=seed) for seed in (1, 2))
        for reading in (0.5, 1.0, 1.5):
            followed.predict()
            followed.correct(reading)
        followed.save(self.path)
        again.restore(self.path)
        copy = deepcopy(followed)
        for one in (followed, again, copy):
            one.predict()
            one.correct(2.0)
        self.assertEqual((again.guesses, copy.guesses), (followed.guesses, followed.guesses))

    def test_other_files_are_refused(self) -> None:
        with self.assertRaises(OSError):
            Calibration.load(self.path)
        NoiseEstimate(1).save(self.path)
        for kind in (Calibration, ChangeDetector):
            with self.assertRaises(ValueError):
                kind.load(self.path)

    def test_what_was_read_stays(self) -> None:
        noise = NoiseEstimate(1)
        noise.observe([1.0, 3.0])
        before = noise.mean
        noise.observe([100.0])
        self.assertEqual(list(before), [2.0])


class PrecisionTests(unittest.TestCase):
    """SuccessorPredictor weighs each feature's error by its precision."""

    OBSERVATIONS = [[[0.4, -0.7]], [[0.1, 0.9]], [[-0.5, 0.2]]]
    ACTIONS, FEATURES = [(0,), (1,), (0,)], [[[1.0, 2.0]], [[-1.0, 0.5]], [[0.3, -0.4]]]

    def trained(self, precision: list[float] | None, device: Device = "cpu",
                **options: Any) -> tuple[float, list[float], SuccessorPredictor]:
        descriptors = options.pop("action_descriptors", None)
        model = SuccessorPredictor(1, 2, (3,), 2, 2, device=device, seed=4, action_descriptors=descriptors, **TIMING)
        loss = model.train_blocks(self.OBSERVATIONS, self.ACTIONS, self.FEATURES, block=3, eta=0.1, optimizer="sgd",
                                  start=True, precision=precision, **options)
        return loss, [value for layer in model.network.state_dict()["layers"]
                      for name in ("weights", "bias") for value in layer[name]], model

    def test_precision_mixes_the_features_updates(self) -> None:
        """The update is linear in the precisions, so it equals the weighted sum of the features' own."""
        options: dict[str, Any]
        for options in (dict(), dict(temporal_credit="forward"), dict(checkpoint_steps=1),
                        dict(action_descriptors=[(0.5,), (-1.0,)])):
            with self.subTest(**options):
                start = [value for layer in SuccessorPredictor(
                    1, 2, (3,), 2, 2, seed=4, action_descriptors=options.get("action_descriptors"),
                    **TIMING).network.state_dict()["layers"] for name in ("weights", "bias") for value in layer[name]]
                plain, even = self.trained(None, **options), self.trained([1.0, 1.0], **options)
                self.assertEqual(plain[:2], even[:2])
                alone = [self.trained(weights, **options)[1] for weights in ([1.0, 0.0], [0.0, 1.0])]
                mixed = self.trained([3.0, 0.5], **options)
                self.assertAlmostEqual(mixed[0], plain[0], places=6)
                for new, first, second, old in zip(mixed[1], *alone, start):
                    self.assertAlmostEqual(new - old, 3.0 * (first - old) + 0.5 * (second - old), places=5)

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_a_gpu_follows_the_cpu(self) -> None:
        own, other = self.trained([3.0, 0.5]), self.trained([3.0, 0.5], device=BLOCK_DEVICE)
        self.assertAlmostEqual(own[0], other[0], places=4)
        for left, right in zip(own[1], other[1]):
            self.assertAlmostEqual(left, right, places=4)
        with self.assertRaisesRegex(ValueError, "single block"):
            other[2].train_blocks(self.OBSERVATIONS, self.ACTIONS, self.FEATURES, block=1, eta=0.1, start=True,
                                  precision=[1.0, 1.0])

    def test_bad_precision_is_refused(self) -> None:
        for precision in ([1.0], [1.0, -1.0], [1.0, float("inf")]):
            with self.assertRaisesRegex(ValueError, "precision"):
                self.trained(precision)


class ChangeTests(unittest.TestCase):
    def detect(self, after: Callable[..., Any], *, before: int = 300, seed: int = 3) -> Change | None:
        generator, detector = Random(seed), ChangeDetector()
        self.assertIsNone(detector.observe([generator.gauss(0, 1) for _ in range(before)]))
        return detector.observe([after(generator) for _ in range(120)])

    def test_a_shift_and_a_spread_are_told_apart(self) -> None:
        shift = self.detect(lambda g: g.gauss(2, 1))
        self.assertEqual(shift.features, {0: "size"})
        self.assertLess(shift.row, 30)
        self.assertEqual(self.detect(lambda g: g.gauss(0, 4)).features, {0: "spread"})
        self.assertEqual(self.detect(lambda g: g.gauss(0, 0.05)).features, {0: "spread"})

    def test_noise_and_single_spikes_are_no_change(self) -> None:
        alarms = sum(self.detect(lambda g: g.gauss(0, 1), before=1500, seed=seed) is not None for seed in range(20, 30))
        self.assertLessEqual(alarms, 1)
        detector, generator = ChangeDetector(), Random(1)
        detector.observe([generator.gauss(0, 1) for _ in range(300)])
        self.assertIsNone(detector.observe([1000.0]))

    def test_it_settles_on_what_is_usual_now(self) -> None:
        generator, detector = Random(5), ChangeDetector(2)
        rows = [[generator.gauss(0, 1), generator.gauss(0, 1)] for _ in range(200)]
        rows += [[generator.gauss(0, 1), generator.gauss(6, 1)] for _ in range(300)]
        found = []
        values, first = [value for row in rows for value in row], 0
        while True:
            change = detector.observe(values[2 * first:])
            if change is None:
                break
            first += change.row + 1
            found.append((first, change.features))
        self.assertEqual([features for _, features in found], [{1: "size"}])
        self.assertAlmostEqual(detector.usual[1], 6.0, delta=0.5)

    def test_bad_settings_are_refused(self) -> None:
        options: dict[str, Any]
        for options in (dict(rate=0.0), dict(spike=20.0), dict(settle=1), dict(features=0)):
            with self.assertRaises(ValueError):
                ChangeDetector(**options)


class UncertaintyTests(unittest.TestCase):
    def test_calibration_learns_how_wrong_a_variance_was(self) -> None:
        calibration, generator = Calibration(rate=0.01), Random(2)
        for _ in range(3000):
            variance = generator.uniform(0.5, 2.0)
            calibration.observe(variance, generator.gauss(0, (4.0 * variance) ** 0.5))
        self.assertAlmostEqual(calibration.scale, 4.0, delta=0.8)
        self.assertAlmostEqual(calibration.calibrated(0.5), 2.0, delta=0.4)
        self.assertAlmostEqual(calibration.coverage, 0.95, delta=0.04)

    def test_kinds_stay_apart(self) -> None:
        report = UncertaintyReport()
        report.set("sensor", 0.5)
        report.set("model", 0.1)
        for _ in range(50):
            report.learned("sensor", 2.0)
        self.assertGreater(report["sensor"], 1.0)
        self.assertAlmostEqual(report["model"], 0.1)
        self.assertIsNone(report["state"])
        self.assertLess(report.precision("sensor"), report.precision("model"))
        self.assertEqual(set(report.report()), {"sensor", "model"})
        with self.assertRaisesRegex(ValueError, "state, model"):
            report.set("mood", 1.0)
        with self.assertRaisesRegex(ValueError, "set the state"):
            report.learned("state", 1.0)
        for refused in (lambda: report.set("sensor", -1.0), lambda: report.precision("sensor", floor=0.0),
                        lambda: report.learned("sensor", float("nan")), lambda: UncertaintyReport(rate=0.0)):
            with self.assertRaises(ValueError):
                refused()
        self.assertGreater(report["sensor"], 1.0)

    def test_models_disagree_where_they_have_not_learned(self) -> None:
        mean, variance = disagreement([[1.0, 5.0], [1.0, 1.0], [1.0, 3.0]])
        self.assertEqual(list(mean), [1.0, 3.0])
        self.assertAlmostEqual(variance[0], 0.0)
        self.assertAlmostEqual(variance[1], 8 / 3, places=6)


if __name__ == "__main__":
    unittest.main()

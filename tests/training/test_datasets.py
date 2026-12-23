"""Turning samples into frames, holding samples out, scaling features and the toy point sets."""

from __future__ import annotations

from collections import Counter
from math import cos, fsum, pi, sin, sqrt
from random import Random
import unittest

from elisa_learn import (DenseGLE, MultilayerGLE, accuracy, final_rates, folds, mean_rates, one_hot,
                                      present, rescale, sequence_batches, spirals, split, standardize, two_moons,
                                      unstandardize)
from training.test_workflow import BATCH, DEVICE, SETTINGS, WIDTHS, frames, network


class DatasetTests(unittest.TestCase):
    def test_present_holds_each_batch_and_fills_the_last(self) -> None:
        held = present([[1., 2.], [3., 4.], [5., 6.]], batch=2, steps=3)
        self.assertEqual(held.shape, (6, 2, 2))
        self.assertEqual(held.tolist(), [[[1., 2.], [3., 4.]]] * 3 + [[[5., 6.], [1., 2.]]] * 3)
        self.assertEqual(present([[1.], [2.], [3.]], 2, 1, drop_last=True).tolist(), [[[1.], [2.]]])
        for wrong in (lambda: present([], 2, 1), lambda: present([[1.], [2., 3.]], 2, 1),
                      lambda: present([[1.]], 2, 1, drop_last=True), lambda: present([[1.]], 1, 0)):
            with self.assertRaises(ValueError):
                wrong()

    def test_final_rates_read_each_sample_at_its_last_held_step(self) -> None:
        rates = [[[step, row] for row in range(2)] for step in range(6)]
        self.assertEqual(final_rates(rates, 3), [[2, 0], [2, 1], [5, 0], [5, 1]])
        self.assertEqual(final_rates(rates, 3, count=3), [[2, 0], [2, 1], [5, 0]])
        with self.assertRaises(ValueError):
            final_rates(rates, 4)

    def test_sequence_batches_carry_each_sequence_through_every_step(self) -> None:
        sequences = [[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]
        batches = sequence_batches(sequences, 2)
        self.assertEqual([view.shape for view in batches], [(3, 2, 1), (3, 2, 1)])
        self.assertEqual(batches[0].tolist(), [[[1.], [4.]], [[2.], [5.]], [[3.], [6.]]])
        self.assertEqual(batches[1].tolist(), [[[7.], [1.]], [[8.], [2.]], [[9.], [3.]]])
        self.assertEqual(len(sequence_batches(sequences, 2, drop_last=True)), 1)
        wide = sequence_batches([[[1., 2.], [3., 4.]]], 1)
        self.assertEqual(wide[0].tolist(), [[[1., 2.]], [[3., 4.]]])
        for wrong in (lambda: sequence_batches([], 1), lambda: sequence_batches([[1.], [1., 2.]], 1),
                      lambda: sequence_batches([[1.]], 2, drop_last=True), lambda: sequence_batches([[1.]], 0)):
            with self.assertRaises(ValueError):
                wrong()

    def test_mean_rates_average_each_row_over_the_steps(self) -> None:
        rates = [[[1., 0.], [0., 2.]], [[3., 0.], [0., 4.]]]
        self.assertEqual(mean_rates(rates), [[2., 0.], [0., 3.]])
        network_rates = network().predict(frames(17, WIDTHS[0], 4), **SETTINGS)
        self.assertEqual(len(mean_rates(network_rates)), BATCH)
        with self.assertRaises(ValueError):
            mean_rates([])

    def test_the_library_adds_and_draws_as_python_does(self) -> None:
        random = Random(3)
        column = [random.uniform(-1., 1.) * 10. ** random.randint(-20, 20) for _ in range(500)]
        self.assertEqual(mean_rates([[[value]] for value in column]), [[fsum(column) / 500]])
        for seed in (0, -7, 2 ** 80, "text"):
            order = list(range(50))
            Random(seed).shuffle(order)
            _, kept, _, held = split([[0.]] * 50, range(50), .2, seed=seed)
            self.assertEqual(held + kept, order)
        generator = Random(9)
        points, _ = two_moons(2, noise=.1, seed=9)
        angle = generator.uniform(0., pi)
        self.assertEqual(points[0], [cos(angle) + generator.gauss(0., .1), sin(angle) + generator.gauss(0., .1)])

    def test_split_holds_out_a_seeded_fraction(self) -> None:
        samples, labels = [[float(value)] for value in range(10)], list(range(10))
        kept, kept_labels, held, held_labels = split(samples, labels, .3, seed=5)
        self.assertEqual((len(kept), len(held)), (7, 3))
        self.assertEqual(sorted(kept_labels + held_labels), labels)
        self.assertEqual([[float(label)] for label in kept_labels], kept)
        self.assertEqual([[float(label)] for label in held_labels], held)
        self.assertEqual(split(samples, labels, .3, seed=5), (kept, kept_labels, held, held_labels))
        self.assertNotEqual(split(samples, labels, .3, seed=6)[3], held_labels)
        self.assertEqual(len(split(samples[:2], labels[:2], .01)[2]), 1)
        for wrong in (lambda: split(samples, labels[:-1], .3), lambda: split(samples, labels, 1.),
                      lambda: split(samples[:1], labels[:1], .5)):
            with self.assertRaises(ValueError):
                wrong()

    def test_folds_hold_out_every_sample_once(self) -> None:
        samples, labels = [[float(value)] for value in range(10)], list(range(10))
        splits = folds(samples, labels, 3, seed=2)
        self.assertEqual(sorted(len(held) for _, _, held, _ in splits), [3, 3, 4])
        self.assertEqual(sorted(label for _, _, _, held_labels in splits for label in held_labels), labels)
        for kept, kept_labels, held, held_labels in splits:
            self.assertEqual(sorted(kept_labels + held_labels), labels)
            self.assertEqual([[float(label)] for label in kept_labels], kept)
            self.assertEqual([[float(label)] for label in held_labels], held)
        self.assertEqual(folds(samples, labels, 3, seed=2), splits)
        for wrong in (lambda: folds(samples, labels, 1), lambda: folds(samples, labels, 11),
                      lambda: folds(samples, labels[:-1], 2)):
            with self.assertRaises(ValueError):
                wrong()

    def test_a_stratified_split_holds_out_each_class_in_proportion(self) -> None:
        labels = [0] * 60 + [1] * 20 + [2] * 10
        samples = [[float(position)] for position in range(len(labels))]
        kept, kept_labels, held, held_labels = split(samples, labels, .2, seed=3, stratify=True)
        self.assertEqual(Counter(held_labels), {0: 12, 1: 4, 2: 2})
        self.assertEqual(Counter(kept_labels), {0: 48, 1: 16, 2: 8})
        self.assertEqual([labels[int(sample[0])] for sample in held], held_labels)
        self.assertEqual(split(samples, labels, .2, seed=3, stratify=True)[3], held_labels)
        with self.assertRaisesRegex(TypeError, "hashable labels"):
            split(samples[:4], [[1.], [0.], [1.], [0.]], .5, stratify=True)

    def test_stratified_folds_give_every_part_each_class_in_proportion(self) -> None:
        labels = [position % 7 // 5 for position in range(70)]
        samples = [[float(position)] for position in range(len(labels))]
        splits = folds(samples, labels, 4, seed=1, stratify=True)
        self.assertEqual(sorted(label for _, _, _, held_labels in splits for label in held_labels), sorted(labels))
        for _, _, held, held_labels in splits:
            share = len(held_labels) * labels.count(1) / len(labels)
            self.assertLessEqual(abs(held_labels.count(1) - share), 1)
            self.assertEqual([labels[int(sample[0])] for sample in held], held_labels)


    def test_standardize_scales_each_feature_by_the_reference(self) -> None:
        samples = [[1., 5., 2.], [3., 5., 4.], [5., 5., 9.]]
        scaled = standardize(samples)
        for column in zip(*scaled):
            self.assertAlmostEqual(sum(column), 0.)
        for column in (0, 2):
            self.assertAlmostEqual(sum(row[column] ** 2 for row in scaled) / 3, 1.)
        self.assertEqual([row[1] for row in scaled], [0., 0., 0.])
        held = standardize([[3., 7., 8.]], reference=samples)
        self.assertEqual(held[0][0], 0.)
        self.assertEqual(held[0][1], 2.)
        self.assertAlmostEqual(held[0][2], (8. - 5.) / (26 / 3) ** .5)
        with self.assertRaises(ValueError):
            standardize([[1., 2.]], reference=samples)
        with self.assertRaises(ValueError):
            standardize([])

    def test_unstandardize_reads_scaled_values_in_the_reference_units(self) -> None:
        targets = [[10., -1.], [14., -1.], [18., -1.]]
        self.assertEqual(unstandardize(standardize(targets), targets), targets)
        self.assertEqual(unstandardize([[0., 0.], [1., 2.]], targets), [[14., -1.], [14. + sqrt(32 / 3), 1.]])
        with self.assertRaises(ValueError):
            unstandardize([[1.]], targets)

    def test_rescale_maps_each_feature_range_onto_low_and_high(self) -> None:
        samples = [[1., 5., 2.], [3., 5., 4.], [5., 5., 10.]]
        self.assertEqual(rescale(samples), [[0., 0., 0.], [.5, 0., .25], [1., 0., 1.]])
        self.assertEqual(rescale(samples, low=-1., high=1.), [[-1., -1., -1.], [0., -1., -.5], [1., -1., 1.]])
        self.assertEqual(rescale([[7., 5., 0.]], samples), [[1.5, 0., -.25]])
        for wrong in (lambda: rescale(samples, low=1., high=1.), lambda: rescale([[1.]], samples),
                      lambda: rescale([])):
            with self.assertRaises(ValueError):
                wrong()

    def test_a_held_dataset_trains_and_scores(self) -> None:
        random = Random(29)
        samples = [[random.uniform(-1, 1) for _ in range(3)] for _ in range(5)]
        labels = [int(sample[0] > 0) for sample in samples]
        classifier = MultilayerGLE([DenseGLE.initialized(BATCH, 3, 2, activation="softmax", seed=4)], device=DEVICE)
        classifier.fit(present(samples, BATCH, 4), present(one_hot(labels, 2), BATCH, 4), epochs=2, eta=.1,
                       **SETTINGS)
        rows = final_rates(classifier.predict(present(samples, BATCH, 4), **SETTINGS), 4, count=len(samples))
        self.assertEqual(len(rows), len(samples))
        self.assertTrue(0. <= accuracy(rows, labels) <= 1.)


    def test_toy_point_sets_take_turns_and_repeat_for_a_seed(self) -> None:
        samples, labels = two_moons(7, noise=0., seed=1)
        self.assertEqual(labels, [0, 1, 0, 1, 0, 1, 0])
        for (x, y), label in zip(samples, labels):
            # Without noise each point lies on its half circle.
            centre = (0., 0.) if label == 0 else (1., .5)
            self.assertAlmostEqual((x - centre[0]) ** 2 + (y - centre[1]) ** 2, 1.)
            self.assertTrue(y >= 0. if label == 0 else y <= .5)
        self.assertEqual(two_moons(5, seed=2), two_moons(5, seed=2))
        self.assertNotEqual(two_moons(5, seed=2), two_moons(5, seed=3))
        arms, arm_labels = spirals(8, 4, noise=0., seed=1)
        self.assertEqual(arm_labels, [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertTrue(all(x * x + y * y <= 1. + 1e-12 for x, y in arms))
        self.assertEqual(spirals(6, seed=4), spirals(6, seed=4))
        for wrong in (lambda: two_moons(0), lambda: two_moons(3, noise=-1.), lambda: spirals(3, 1),
                      lambda: spirals(3, turns=0.)):
            with self.assertRaises(ValueError):
                wrong()


if __name__ == "__main__":
    unittest.main()

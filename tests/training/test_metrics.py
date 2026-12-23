"""Classification targets and scores, and regression scores."""

from __future__ import annotations

from array import array
from math import log
import unittest

from elisa_learn import (DenseGLE, MultilayerGLE, accuracy, balanced_accuracy, class_scores,
                                      confusion_matrix, cross_entropy, mean_absolute_error, mean_squared_error,
                                      one_hot, predicted_labels, r2_score, roc_auc, top_k_accuracy)
from training.test_workflow import BATCH, DEVICE, SETTINGS, frames


class MetricTests(unittest.TestCase):
    def test_one_hot_marks_each_label(self) -> None:
        self.assertEqual(one_hot([2, 0], 3), [[0., 0., 1.], [1., 0., 0.]])
        with self.assertRaises(ValueError):
            one_hot([3], 3)

    def test_predicted_labels_take_each_rows_largest_rate(self) -> None:
        rates = [[.7, .2, .1], [.1, .3, .6], [.4, .4, .2]]
        self.assertEqual(predicted_labels(rates), [0, 2, 0])
        self.assertEqual(predicted_labels([[[0., 1.]], [[1., 0.]]]), [0])

    def test_accuracy_and_cross_entropy_read_the_last_step(self) -> None:
        rates = [[.7, .2, .1], [.1, .3, .6]]
        self.assertEqual(accuracy(rates, [0, 1]), .5)
        self.assertAlmostEqual(cross_entropy(rates, [0, 2]), -(log(.7) + log(.6)) / 2)
        network = MultilayerGLE([DenseGLE.initialized(2, 3, 3, activation="softmax", seed=3)], device=DEVICE)
        predicted = network.predict(frames(16, 3, 4), **SETTINGS)
        last = predicted.tolist()[-1]
        labels = [max(range(3), key=row.__getitem__) for row in last]
        self.assertEqual(accuracy(predicted, labels), 1.)
        self.assertAlmostEqual(cross_entropy(predicted, labels), cross_entropy(last, labels))

    def test_top_k_accuracy_counts_labels_among_the_largest_rates(self) -> None:
        rates = [[.7, .2, .1], [.1, .3, .6], [.2, .5, .3], [.5, .5, 0.]]
        labels = [1, 1, 0, 1]
        self.assertEqual(top_k_accuracy(rates, labels, 1), accuracy(rates, labels))
        self.assertEqual(top_k_accuracy(rates, labels, 2), 3 / 4)
        self.assertEqual(top_k_accuracy(rates, labels, 3), 1.)
        for wrong in (lambda: top_k_accuracy(rates, labels, 0), lambda: top_k_accuracy(rates, labels, 4),
                      lambda: top_k_accuracy(rates, labels[:2], 1)):
            with self.assertRaises(ValueError):
                wrong()

    def test_confusion_matrix_counts_labels_against_predictions(self) -> None:
        rates = [[.7, .2, .1], [.1, .3, .6], [.2, .5, .3], [.6, .3, .1]]
        self.assertEqual(confusion_matrix(rates, [0, 1, 1, 2]), [[1, 0, 0], [0, 1, 1], [1, 0, 0]])
        matrix = confusion_matrix(rates, [0, 2, 1, 0])
        self.assertEqual(sum(matrix[row][row] for row in range(3)) / len(rates), accuracy(rates, [0, 2, 1, 0]))
        with self.assertRaises(ValueError):
            confusion_matrix(rates, [0, 1, 3, 0])
        with self.assertRaises(ValueError):
            confusion_matrix(rates, [0, 1])

    def test_class_scores_read_precision_recall_and_f1(self) -> None:
        scores = class_scores([[3, 1, 0], [2, 2, 0], [0, 0, 0]])
        self.assertEqual([score["support"] for score in scores], [4, 4, 0])
        self.assertEqual((scores[0]["precision"], scores[0]["recall"]), (3 / 5, 3 / 4))
        self.assertAlmostEqual(scores[0]["f1"], 2 * (3 / 5) * (3 / 4) / (3 / 5 + 3 / 4))
        self.assertEqual((scores[1]["precision"], scores[1]["recall"]), (2 / 3, 1 / 2))
        self.assertEqual(scores[2], {"precision": 0., "recall": 0., "f1": 0., "support": 0})
        with self.assertRaises(ValueError):
            class_scores([[1, 0]])

    def test_balanced_accuracy_weighs_every_class_alike(self) -> None:
        common = [[1., 0.]] * 4
        self.assertEqual(accuracy(common, [0, 0, 0, 1]), .75)
        self.assertEqual(balanced_accuracy(common, [0, 0, 0, 1]), .5)
        self.assertEqual(balanced_accuracy([[1., 0.], [0., 1.], [0., 1.]], [0, 1, 1]), 1.)
        # A class nobody carries does not count.
        self.assertEqual(balanced_accuracy([[1., 0., 0.], [0., 1., 0.]], [0, 0]), .5)

    def test_roc_auc_is_the_chance_a_class_row_outranks_another(self) -> None:
        rates = [[.9, .1], [.6, .4], [.65, .35], [.2, .8]]
        self.assertEqual(roc_auc(rates, [0, 0, 1, 1]), .75)
        self.assertEqual(roc_auc(rates, [0, 1, 0, 1]), 1.)
        self.assertEqual(roc_auc([[0., .5], [0., .5], [0., .7]], [0, 1, 1]), .75)
        # A (steps, batch, classes) view is scored at its last step.
        self.assertEqual(roc_auc([[[0., 0.]] * 4, rates], [0, 0, 1, 1]), .75)
        three = [[.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.5, .05, .45]]
        # Classes 0 and 2 rank perfectly; class 1's second row ranks below both rows outside it.
        self.assertAlmostEqual(roc_auc(three, [0, 1, 2, 1]), (1. + .5 + 1.) / 3)
        with self.assertRaisesRegex(ValueError, "both inside and outside"):
            roc_auc([[0., 1.], [1., 0.]], [1, 1])
        for wrong in (lambda: roc_auc([[1.]], [0]), lambda: roc_auc(rates, [0, 1]),
                      lambda: roc_auc(rates, [0, 1, 2, 0])):
            with self.assertRaises(ValueError):
                wrong()

    def test_regression_scores_compare_every_value(self) -> None:
        predicted, expected = [[1., 2.], [3., 5.]], [[1., 4.], [2., 5.]]
        self.assertEqual(mean_squared_error(predicted, expected), (0 + 4 + 1 + 0) / 4)
        self.assertEqual(mean_absolute_error(predicted, expected), (0 + 2 + 1 + 0) / 4)
        self.assertEqual(r2_score(expected, expected), 1.)
        first = 1 - 1 / ((1 - 1.5) ** 2 + (2 - 1.5) ** 2)
        second = 1 - 4 / ((4 - 4.5) ** 2 + (5 - 4.5) ** 2)
        self.assertAlmostEqual(r2_score(predicted, expected), (first + second) / 2)
        self.assertEqual(r2_score([[2.], [2.]], [[2.], [2.]]), 1.)
        self.assertEqual(r2_score([[1.], [3.]], [[2.], [2.]]), 0.)
        self.assertEqual(mean_squared_error([1., 3.], [[1.], [1.]]), 2.)
        for wrong in (lambda: mean_squared_error(predicted, expected[:1]),
                      lambda: mean_absolute_error([[1., 2.]], [[1.]]), lambda: r2_score(1., 1.)):
            with self.assertRaises(ValueError):
                wrong()

    def test_regression_scores_read_predictions_as_accuracy_does(self) -> None:
        network = MultilayerGLE([DenseGLE.initialized(BATCH, 3, 2, seed=4)], device=DEVICE)
        inputs, targets = frames(17, 3, 4), frames(18, 2, 4)
        predicted = network.predict(inputs, **SETTINGS)
        last = predicted.tolist()[-1]
        for score in (mean_squared_error, mean_absolute_error, r2_score):
            self.assertEqual(score(predicted, targets[-1]), score(last, targets[-1]))
        flat = [value for frame in predicted.tolist() for row in frame for value in row]
        expected = [value for frame in targets for row in frame for value in row]
        self.assertAlmostEqual(mean_squared_error(predicted, targets),
                               sum((guess - truth) ** 2 for guess, truth in zip(flat, expected)) / len(flat))

    def test_buffers_and_lists_score_alike(self) -> None:
        frame, labels = [[0.1, 0.7, 0.2], [0.5, 0.3, 0.2], [0.2, 0.2, 0.6]], [1, 2, 2]
        steps = [[[1., 0., 0.]] * 3, frame]
        flat = [value for step in steps for row in step for value in row]
        for letter in "fd":
            view = memoryview(array(letter, flat)).cast("B").cast(letter, [2, 3, 3])
            for held in (labels, array("q", labels), memoryview(array("q", labels)).toreadonly(), array("i", labels)):
                self.assertEqual(accuracy(view, held), 2 / 3)
                self.assertEqual(confusion_matrix(view, held), confusion_matrix(steps, labels))
                self.assertAlmostEqual(cross_entropy(view, held), cross_entropy(frame, labels), places=6)
                self.assertAlmostEqual(roc_auc(view, held), roc_auc(frame, labels))

    def test_refusals_name_the_label_and_the_shape(self) -> None:
        rates = [[0.4, 0.6], [0.5, 0.5]]
        for score in (confusion_matrix, cross_entropy, balanced_accuracy, roc_auc):
            for label in (2, -1):
                with self.assertRaisesRegex(ValueError, rf"labels\[1\] is {label}, outside 0 to 1"):
                    score(rates, [0, label])
        with self.assertRaisesRegex(ValueError, "labels.0. is 5"):
            one_hot([5], 3)
        self.assertEqual(one_hot([], 3), [])
        # A label that names no class is only a miss.
        self.assertEqual(accuracy(rates, [1, 7]), 0.5)
        for wrong in ([], [[]], [[0.1, 0.9], [1.0]], [0.1, 0.9]):
            with self.assertRaises(ValueError):
                predicted_labels(wrong)


if __name__ == "__main__":
    unittest.main()

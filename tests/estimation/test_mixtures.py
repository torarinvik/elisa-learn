"""Packed trust updates for independent estimators."""

from __future__ import annotations

from array import array
from math import inf, log
import unittest

from elisa_learn.estimation import CategoricalFilter, MixtureEstimator


def mixture(count: int, switch: float) -> MixtureEstimator:
    members = [CategoricalFilter([[1]], [[p, 1 - p]]) for p in (0.25, 0.75, 0.5, 0.125)[:count]]
    return MixtureEstimator(members, prior=[1] + [0] * (count - 1), switch=switch)


class PackedTrustTests(unittest.TestCase):
    def test_consecutive_blocks_match_stepwise_switch_and_correction(self) -> None:
        for count, switch in ((1, 0.2), (2, 0), (4, 0.0123)):
            reference = mixture(count, switch)
            packed = mixture(count, switch)
            for observations in ([], [1], [0, 1], [1, 0, 0], [0] * 32):
                expected = []
                for observation in observations:
                    reference.predict()
                    expected.append(reference.correct(observation))
                rows = array("d", (log((p, 1 - p)[obs]) for p in (0.25, 0.75, 0.5, 0.125)[:count]
                                   for obs in observations))
                scores = array("d", [0]) * len(observations)
                packed.combine_into(rows, scores)
                self.assertEqual(list(scores), expected)
                self.assertEqual(packed.trust, reference.trust)

    def test_block_major_stream_matches_separate_batches(self) -> None:
        for block in (1, 2, 3, 1024):
            reference = mixture(2, 0.125)
            packed = mixture(2, 0.125)
            rows = array("d", (-i % 17 - 17.0 for i in range(2 * block * 5)))
            expected = array("d")
            part = array("d", [0]) * block
            for start in range(0, len(rows), 2 * block):
                reference.combine_into(rows[start:start + 2 * block], part)
                expected.extend(part)
            scores = array("d", [0]) * len(expected)
            packed.combine_into(rows, scores, block=block)
            self.assertEqual(scores, expected)
            self.assertEqual(packed.trust, reference.trust)

    def test_reject_partial_blocks_before_writing(self) -> None:
        packed = mixture(2, 0.25)
        scores = array("d", [7]) * 3
        for block in (0, -1, 2, 4):
            with self.assertRaises(ValueError):
                packed.combine_into(array("d", [0] * 6), scores, block=block)
            self.assertEqual(packed.trust, (1, 0))
            self.assertEqual(list(scores), [7] * 3)

    def test_prepared_buffers_follow_current_trust_and_release_on_drop(self) -> None:
        packed, reference = mixture(2, 0.25), mixture(2, 0.25)
        rows = array("d", [0, -1, -2, -3])
        scores = array("d", [0, 0])
        expected = scores[:]
        update = packed.prepare_combination(rows, scores, block=1)
        for buffer in (rows, scores):
            with self.assertRaises(BufferError):
                buffer.append(0)
        for value in (-1, -4):
            rows[0] = value
            update()
            reference.combine_into(rows, expected, block=1)
            self.assertEqual(scores, expected)
            self.assertEqual(packed.trust, reference.trust)
            for model in (packed, reference):
                model.predict()
                model.correct(0)
        rows[0] = float("nan")
        with self.assertRaises(ValueError):
            update()
        self.assertEqual(packed.trust, reference.trust)
        packed.estimators.pop()
        with self.assertRaisesRegex(ValueError, "weight"):
            update()
        del update
        rows.append(0)
        scores.append(0)

    def test_late_failure_preserves_trust_for_retry(self) -> None:
        packed = mixture(2, 0.25)
        scores = array("d", [0]) * 3
        for bad in (-inf, float("nan"), inf):
            with self.assertRaises(ValueError):
                packed.combine_into(array("d", [0, 0, bad] * 2), scores)
            self.assertEqual(packed.trust, (1, 0))
        packed.combine_into(array("d", [0] * 6), scores)
        self.assertAlmostEqual(packed.trust[0], 0.5625)

    def test_invalid_buffers_and_changed_members(self) -> None:
        packed = mixture(1, 0)
        scores = array("d", [0])
        for rows in (scores, array("d"), array("f", [0])):
            with self.assertRaises(ValueError):
                packed.combine_into(rows, scores)
        packed.estimators.clear()
        with self.assertRaises(ValueError):
            packed.combine_into(array("d", [0]), scores)

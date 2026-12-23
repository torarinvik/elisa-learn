"""Paired objectives keep comparisons inside each step of a native block."""

from __future__ import annotations

import unittest
from array import array
from typing import Any
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.objectives import (
    CosineContrast,
    DistanceContrast,
    Invariance,
    Recognition,
    TripletContrast,
)

from .test_objectives import noise, shaped


class PairedSteps(unittest.TestCase):
    def test_one_call_matches_independent_steps(self) -> None:
        steps, batch, width = 7, 12, 5
        span = batch * width
        values = noise(span * steps)
        rates = shaped(values, steps, batch, width)
        marks = array("f", [0, 1, 1, 1, 0, 0, 1] * 6)
        for member, entry, labels in (
            (Invariance(0.4), "invariance_steps", None),
            (TripletContrast(0.3, margin=0.2), "triplet_steps", None),
            (Recognition(0.8, temperature=0.7), "recognition_steps", None),
            (DistanceContrast(0.5), "distance_steps", marks),
            (CosineContrast(0.6), "cosine_steps", marks[:6]),
        ):
            with self.subTest(entry=entry):
                actual = noise(len(values), 19)
                expected = actual[:]
                total = 0.0
                for step in range(steps):
                    section = slice(step * span, (step + 1) * span)
                    inputs: dict[str, Any] = {}
                    if labels is not None:
                        inputs["alike"] = labels if len(labels) == 6 else labels[step * 6:(step + 1) * 6]
                    total += member.add(shaped(values[section], batch, width), memoryview(expected)[section], **inputs)
                with patch.object(_cpu, entry, wraps=getattr(_cpu, entry)) as native:
                    inputs = {} if labels is None else {"alike": labels}
                    loss = member.add(rates, actual, **inputs)
                    native.assert_called_once()
                self.assertEqual(loss, total / steps)
                self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_invalid_layout_is_rejected_before_writing(self) -> None:
        rates = shaped(noise(96), 4, 6, 4)
        for member in (DistanceContrast(), CosineContrast()):
            for length in (2, 11, 13):
                signals = noise(96, 12)
                with self.assertRaises(ValueError):
                    member.add(rates, signals, alike=array("f", [1]) * length)
                self.assertEqual(signals, noise(96, 12))

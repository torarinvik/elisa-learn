"""Native local learning keeps row order and the per-step rate divisor."""

from __future__ import annotations

import unittest
from copy import deepcopy
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.objectives import LocalObjective

from .test_objectives import noise, shaped


class LocalBlocks(unittest.TestCase):
    def test_block_matches_individual_state_transitions(self) -> None:
        for lateral in (0.0, 0.7):
            member = LocalObjective(12, weight=0.37, rate=0.05, floor=1.3, spread=0.55,
                                    decorrelate=lateral, target=0.3, homeostasis=0.24, sparse=0.1, group=4)
            reference = deepcopy(member)
            for steps, batch, weight in ((9, 3, 0.37), (1, 8, 0.0), (13, 2, 0.8)):
                member.weight = reference.weight = weight
                member.wishes["spread"] = reference.wishes["spread"] = 0.37
                member.wishes["floor"] = reference.wishes["floor"] = 1.17
                span = batch * 12
                values = noise(steps * span)
                signals = noise(len(values), 23)
                expected = signals[:]
                wishes = reference.wishes.copy()
                for key in ("spread", "decorrelate", "homeostasis", "sparse"):
                    wishes[key] *= weight
                for step in range(steps):
                    section = slice(step * span, (step + 1) * span)
                    self.assertTrue(_cpu.streaming_signals(reference._local, values[section], wishes,
                                                           memoryview(expected)[section]))
                with patch.object(_cpu, "streaming_block", wraps=_cpu.streaming_block) as native:
                    loss = member.add(shaped(values, steps, batch, 12), signals)
                    native.assert_called_once()
                variance = reference._local["variance"]
                lack = sum(max(0.0, wishes["floor"] - value ** 0.5) for value in variance)
                self.assertEqual(loss, lack / len(variance))
                self.assertEqual(signals, expected)
                self.assertEqual(member._local, reference._local)
                self.assertEqual(member.stable_rate, reference.stable_rate)

    def test_bad_layout_preserves_state_and_signals(self) -> None:
        member = LocalObjective(4, decorrelate=1.0)
        state = deepcopy(member._local)
        for width, count in ((2, 24), (4, 23), (4, 25)):
            signals = noise(count, 9)
            with self.assertRaises(ValueError):
                member.add(shaped(noise(24), 3, 8 // width, width), signals)
            self.assertEqual(member._local, state)
            self.assertEqual(signals, noise(count, 9))

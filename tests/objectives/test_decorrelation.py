"""Independent covariance blocks share scratch and one seeded stream."""

from __future__ import annotations

import unittest
from array import array

from elisa_learn import _cpu
from elisa_learn.objectives import Decorrelation

from .test_objectives import noise, shaped


class DecorrelationBlocks(unittest.TestCase):
    def test_independent_losses_signals_and_stream(self) -> None:
        for group in (None, 3, 8):
            serial = Decorrelation(0.75, group=group, seed=17)
            batched = Decorrelation(0.75, group=group, seed=17)
            for width in (7, 8, 3, 13):
                span = 5 * width
                rates = noise(9 * span)
                signals = noise(len(rates), 12)
                expected = signals[:]
                losses = array("d", [-1]) * 9
                batched.add_blocks(shaped(rates, 9, 5, width), signals, losses)
                for index, loss in enumerate(losses):
                    block = slice(index * span, (index + 1) * span)
                    self.assertEqual(loss, serial.add(shaped(rates[block], 5, width), memoryview(expected)[block]))
                self.assertEqual(expected.tobytes(), signals.tobytes())
                self.assertEqual(batched._state, serial._state)

    def test_single_block_failure_stops_the_sequence(self) -> None:
        member = Decorrelation(group=3)
        rates = noise(48)
        rates[0] = float("nan")
        signals = noise(48, 13)
        untouched = signals[24:]
        losses = array("d", [-1, -1])
        with self.assertRaises(ValueError):
            member.add_blocks(shaped(rates, 2, 4, 6), signals, losses)
        self.assertEqual(signals[24:], untouched)
        self.assertEqual(losses[1], -1)

    def test_bad_buffers_do_not_advance_or_write(self) -> None:
        member = Decorrelation(group=3)
        state = member._state[:]
        rates = shaped(noise(48), 2, 4, 6)
        signals = noise(48, 13)
        losses = array("d", [-1, -1])
        for source, output, report in (
            (rates, signals, losses[:1]), (rates, signals[:-1], losses),
            (shaped(noise(12), 2, 1, 6), signals[:12], losses),
            (rates, rates, losses), (rates, signals, memoryview(losses).toreadonly()),
        ):
            with self.assertRaises((ValueError, TypeError)):
                member.add_blocks(source, output, report)
        for order in (array("I"), array("I", range(5))):
            self.assertFalse(_cpu.decorrelate_blocks(noise(48), 6, member._state, 3, order, 1.0, signals, losses))
        self.assertEqual(member._state, state)
        self.assertEqual(signals, noise(48, 13))
        self.assertEqual(list(losses), [-1, -1])

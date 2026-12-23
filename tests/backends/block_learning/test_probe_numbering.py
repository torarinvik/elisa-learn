"""A batch split among calls probes as it would whole: each sample draws its noise by its place in the whole batch."""

from __future__ import annotations

from math import sin
from typing import TYPE_CHECKING, Any
import unittest

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import MultilayerGLE

if TYPE_CHECKING:
    from array import array

    from elisa_learn import BlockPause
    from elisa_learn._types import Dynamics

WHOLE, WIDTHS, STEPS = 4, (2, 5, 3), 6
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
INPUTS = [[[sin(.7 * step + sample + feature) for feature in range(WIDTHS[0])] for sample in range(WHOLE)]
          for step in range(STEPS)]
TARGETS = [[[.5 * sin(.3 * step + 2 * sample + output) for output in range(WIDTHS[-1])] for sample in range(WHOLE)]
           for step in range(STEPS)]


def probe_gradient(first: int, count: int, numbered: bool = True) -> array[float]:
    """The first probe's gradient of a network that trains on samples `first` to `first + count` of the batch."""
    model = MultilayerGLE.from_widths(WHOLE, WIDTHS, seed=2).with_batch(count, device=BLOCK_DEVICE)
    probes = []

    def keep_probe(pause: BlockPause) -> None:
        if pause.kind == "probe":
            probes.append(pause.gradient())

    placed = {"first_sample": first, "whole_batch": WHOLE} if numbered else {}
    model.train_blocks([frame[first:first + count] for frame in INPUTS], [frame[first:first + count] for frame in TARGETS],
                       block=STEPS, eta=1.0, optimizer="gauss_newton", probe_every=1, before_step=keep_probe,
                       **INTEGRATION, **placed)
    return probes[0]


def assert_close(test: ProbeNumbering, values: array[float], others: list[float], tolerance: float) -> None:
    scale = max(abs(value) for value in values)
    test.assertTrue(all(abs(value - other) <= tolerance * scale for value, other in zip(values, others)),
                    max(abs(value - other) for value, other in zip(values, others)) / scale)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class ProbeNumbering(unittest.TestCase):
    def test_the_halves_of_a_batch_probe_as_the_whole_batch_does(self) -> None:
        # Each gradient is a mean over its own batch, so the whole batch's is the mean of the halves'.
        whole = probe_gradient(0, WHOLE)
        halves = [probe_gradient(0, WHOLE // 2), probe_gradient(WHOLE // 2, WHOLE // 2)]
        assert_close(self, whole, [(first + second) / 2 for first, second in zip(*halves)], 1e-5)

    def test_halves_that_do_not_say_where_they_lie_draw_other_noise(self) -> None:
        whole = probe_gradient(0, WHOLE)
        halves = [probe_gradient(0, WHOLE // 2, numbered=False), probe_gradient(WHOLE // 2, WHOLE // 2, numbered=False)]
        mean = [(first + second) / 2 for first, second in zip(*halves)]
        self.assertGreater(max(abs(value - other) for value, other in zip(whole, mean)), 1e-3 * max(map(abs, whole)))

    def test_the_whole_batch_numbered_as_itself_probes_as_before(self) -> None:
        model = MultilayerGLE.from_widths(WHOLE, WIDTHS, seed=2, device=BLOCK_DEVICE)
        settings: dict[str, Any] = dict(block=STEPS, eta=1.0, optimizer="gauss_newton", probe_every=1, **INTEGRATION)
        plain = model.copy().train_blocks(INPUTS, TARGETS, **settings)
        self.assertEqual(model.train_blocks(INPUTS, TARGETS, first_sample=0, whole_batch=WHOLE, **settings), plain)

    def test_a_batch_must_lie_inside_the_whole_one(self) -> None:
        model = MultilayerGLE.from_widths(WHOLE, WIDTHS, seed=2, device=BLOCK_DEVICE)
        settings: dict[str, Any] = dict(block=STEPS, eta=.1, **INTEGRATION)
        placed: dict[str, Any]
        for placed, error in (({"first_sample": 1, "whole_batch": WHOLE}, ValueError),
                              ({"first_sample": 0, "whole_batch": WHOLE - 1}, ValueError),
                              ({"first_sample": 2}, ValueError), ({"first_sample": 0.5, "whole_batch": 8}, TypeError)):
            with self.subTest(**placed), self.assertRaises(error):
                model.train_blocks(INPUTS, TARGETS, **settings, **placed)


if __name__ == "__main__":
    unittest.main()

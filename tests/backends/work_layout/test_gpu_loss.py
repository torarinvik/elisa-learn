"""On CUDA and ROCm the matrix path's loss adds each step's squared errors in 256 interleaved shares, then the shares,
then the steps, all in order."""

from __future__ import annotations

from array import array
import os
from random import Random
from typing import TYPE_CHECKING
import unittest

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from collections.abc import Sequence


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
# A hidden layer of 19,200 weights takes the matrix path; 33 samples of ten outputs leave the shares uneven.
BATCH, WIDTHS, STEPS = 33, (64, 300, 10), 5
# The threads of the block that sums one step.
SHARES = 256


def single(value: float) -> float:
    """`value` rounded to single precision."""
    return array("f", [value])[0]


def step_sum(squares: Sequence[float]) -> float:
    """One step's sum: each share adds every 256th square from its own on, and the shares are added in order."""
    shares = []
    for share in range(SHARES):
        total = 0.
        for square in squares[share::SHARES]:
            total += square
        shares.append(total)
    total = 0.
    for share in shares:
        total += share
    return total


@unittest.skipUnless(DEVICE in ("cuda", "rocm"), "the matrix path runs on CUDA and ROCm")
class MatrixLossTests(unittest.TestCase):
    def test_the_loss_adds_every_step_after_the_last_in_order(self) -> None:
        random = Random(5)
        layers = [DenseGLE(BATCH, inputs, outputs, [random.uniform(-.2, .2) for _ in range(inputs * outputs)])
                  for inputs, outputs in zip(WIDTHS, WIDTHS[1:])]
        network = MultilayerGLE(layers, device=DEVICE)
        inputs = [[[random.uniform(-1, 1) for _ in range(WIDTHS[0])] for _ in range(BATCH)] for _ in range(STEPS)]
        targets = [[[single(random.uniform(-.5, .5)) for _ in range(WIDTHS[-1])] for _ in range(BATCH)]
                   for _ in range(STEPS)]
        loss, trajectory = network.train(inputs, targets, dt=.1, tau_m=.4, tau_r=.3, eta=.05, record_layer=-1)
        total = 0.
        for frame, rates in zip(targets, trajectory.tolist()):
            squares = [single(single(target - rate) ** 2)
                       for row, rate_row in zip(frame, rates) for target, rate in zip(row, rate_row)]
            total += step_sum(squares)
        self.assertEqual(loss, single(total / (STEPS * BATCH * WIDTHS[-1])))


if __name__ == "__main__":
    unittest.main()

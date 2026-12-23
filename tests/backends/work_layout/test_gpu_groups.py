"""On Metal each thread of a large segment takes a group of samples or outputs; the bits match taking them one at a time."""

from __future__ import annotations

import os
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Device


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
# The first layer is too large to sweep. Alone, most segments take groups of four or none. Sixty-four
# networks together take groups of sixteen, with a short group at the end of the samples and of the outputs.
WIDTHS = (30, 600, 7)
BATCH, STEPS, NETWORKS = 10, 3, 64
OPTIONS: dict[str, Any] = dict(dt=.1, tau_m=.4, tau_r=.3, eta=.05, eta_backward=.01, weight_decay=.1)


def matrix(random: Random, rows: int, columns: int) -> list[float]:
    """Weights small enough that a row of `columns` of them keeps its sum near one."""
    return [random.uniform(-1., 1.) / columns ** .5 for _ in range(rows * columns)]


def network(seed: int, device: Device) -> MultilayerGLE:
    random = Random(seed)
    hidden = DenseGLE(BATCH, WIDTHS[0], WIDTHS[1], matrix(random, WIDTHS[1], WIDTHS[0]), activation="tanh")
    # The output layer's backward weights take the feedback's other way through memory.
    output = DenseGLE(BATCH, WIDTHS[1], WIDTHS[2], matrix(random, WIDTHS[2], WIDTHS[1]),
                      backward_weights=matrix(random, WIDTHS[1], WIDTHS[2]))
    return MultilayerGLE([hidden, output], device=device)


def chunk(random: Random, width: int) -> list[list[list[float]]]:
    return [[[random.uniform(-1., 1.) for _ in range(width)] for _ in range(BATCH)] for _ in range(STEPS)]


@unittest.skipUnless(DEVICE == "metal", "Metal threads take groups")
class GroupedThreadTests(unittest.TestCase):
    def test_networks_taken_in_groups_match_each_alone(self) -> None:
        random = Random(5)
        inputs = [chunk(random, WIDTHS[0]) for _ in range(NETWORKS)]
        targets = [chunk(random, WIDTHS[-1]) for _ in range(NETWORKS)]
        population = GLEPopulation([network(seed, "cpu") for seed in range(NETWORKS)], device=DEVICE)
        alone = [network(seed, DEVICE) for seed in range(NETWORKS)]
        for _ in range(2):
            together = population.train(inputs, targets, **OPTIONS)
            apart = [member.train(data, target, **OPTIONS) for member, data, target in zip(alone, inputs, targets)]
            self.assertEqual(list(together), apart)
        self.assertEqual(population.state_dicts(), [member.state_dict() for member in alone])


if __name__ == "__main__":
    unittest.main()

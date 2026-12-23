"""Each output neuron computes the same bits wherever it sits in its layer."""

from __future__ import annotations

import os
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from collections.abc import Sequence


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
# Seven outputs: on the CPU the first four sum their drives side by side and the last three one at a time.
INPUTS, OUTPUTS, BATCH, STEPS = 5, 7, 3, 3
ORDER = (6, 2, 5, 0, 4, 1, 3)
OPTIONS: dict[str, Any] = dict(dt=.2, tau_m=.7, tau_r=.4, eta=.05)
PER_OUTPUT = ("soma", "error_state", "rates", "errors")


def layer(weights: list[float], bias: list[float], order: Sequence[int]) -> DenseGLE:
    """A tanh layer whose output `position` is output `order[position]` of the given weights and bias."""
    rows = [weights[output * INPUTS:(output + 1) * INPUTS] for output in order]
    return DenseGLE(BATCH, INPUTS, OUTPUTS, [weight for row in rows for weight in row],
                    bias=[bias[output] for output in order], activation="tanh")


def by_sample(values: list[float], order: list[int]) -> list[list[float]]:
    """Per-output values of every sample, put back into the original output order."""
    rows = [values[sample * OUTPUTS:(sample + 1) * OUTPUTS] for sample in range(BATCH)]
    return [[row[order.index(output)] for output in range(OUTPUTS)] for row in rows]


class OutputOrderTests(unittest.TestCase):
    def test_reordered_outputs_reach_the_same_bits(self) -> None:
        random = Random(4)
        weights = [random.uniform(-.6, .6) for _ in range(INPUTS * OUTPUTS)]
        bias = [random.uniform(-.2, .2) for _ in range(OUTPUTS)]
        inputs = [[[random.uniform(-1., 1.) for _ in range(INPUTS)] for _ in range(BATCH)] for _ in range(STEPS)]
        targets = [[[random.uniform(-1., 1.) for _ in range(OUTPUTS)] for _ in range(BATCH)] for _ in range(STEPS)]
        order = list(range(OUTPUTS))
        states = []
        for outputs in (order, list(ORDER)):
            network = MultilayerGLE([layer(weights, bias, outputs)], device=DEVICE)
            permuted_targets = [[[row[output] for output in outputs] for row in step] for step in targets]
            for _ in range(2):
                network.train(inputs, permuted_targets, **OPTIONS)
            states.append((network.state_dict()["layers"][0], outputs))
        (original, _), (reordered, outputs) = states
        for field in PER_OUTPUT:
            with self.subTest(field=field):
                self.assertEqual(by_sample(reordered[field], outputs), by_sample(original[field], order))
        rows = [reordered["weights"][position * INPUTS:(position + 1) * INPUTS] for position in range(OUTPUTS)]
        self.assertEqual([rows[outputs.index(output)] for output in range(OUTPUTS)],
                         [original["weights"][output * INPUTS:(output + 1) * INPUTS] for output in range(OUTPUTS)])
        self.assertEqual([reordered["bias"][outputs.index(output)] for output in range(OUTPUTS)], original["bias"])


if __name__ == "__main__":
    unittest.main()

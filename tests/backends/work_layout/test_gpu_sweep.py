"""On Metal a lone network of small layers sweeps each step through every layer at once; the bits match taking the layers in order."""

from __future__ import annotations

import os
from random import Random
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from elisa_learn._types import Activation, Device, NetworkFrames


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
# A profiled chunk times every piece of a layer's work alone, so it takes the layers in order and never sweeps.
IN_ORDER = {"ELISA_GPU_PROFILE": "1"}
# Every layer is small enough to sweep. The first layer feeds back on the last step only. The widest
# layer has twelve neurons, so a threadgroup takes five samples and the batch ends in a short group.
WIDTHS = (5, 12, 9, 4)
BATCH, STEPS = 7, 4
OPTIONS: dict[str, Any] = dict(dt=.1, tau_m=.4, tau_r=.3, eta=.05, eta_backward=.02, weight_decay=.1)


def matrix(random: Random, rows: int, columns: int) -> list[float]:
    return [random.uniform(-.5, .5) for _ in range(rows * columns)]


def network(seed: int, device: Device, last_activation: Activation = "tanh",
            widths: Sequence[int] = WIDTHS) -> MultilayerGLE:
    random = Random(seed)
    first = DenseGLE(BATCH, widths[0], widths[1], matrix(random, widths[1], widths[0]), activation="tanh")
    # The middle layer carries its errors back through weights of its own.
    middle = DenseGLE(BATCH, widths[1], widths[2], matrix(random, widths[2], widths[1]), activation="relu",
                      backward_weights=matrix(random, widths[1], widths[2]))
    last = DenseGLE(BATCH, widths[2], widths[3], matrix(random, widths[3], widths[2]), activation=last_activation)
    return MultilayerGLE([first, middle, last], device=device)


def chunk(random: Random, width: int) -> list[list[list[float]]]:
    return [[[random.uniform(-1., 1.) for _ in range(width)] for _ in range(BATCH)] for _ in range(STEPS)]


@unittest.skipUnless(DEVICE == "metal", "Metal sweeps networks of small layers")
class SweepTests(unittest.TestCase):
    def assert_sweep_matches_order(self, make: Callable[[], MultilayerGLE], inputs: NetworkFrames,
                                   targets: NetworkFrames, **options: Any) -> None:
        swept, ordered = make(), make()
        for _ in range(2):
            result = swept.train(inputs, targets, **options)
            with mock.patch.dict(os.environ, IN_ORDER):
                expected = ordered.train(inputs, targets, **options)
            self.assertEqual(result, expected)
        self.assertEqual(swept.state_dict(), ordered.state_dict())

    def test_a_sweep_matches_the_layers_in_order(self) -> None:
        random = Random(3)
        self.assert_sweep_matches_order(lambda: network(1, DEVICE), chunk(random, WIDTHS[0]),
                                        chunk(random, WIDTHS[-1]), **OPTIONS)

    def test_a_softmax_layer_settles_within_the_sweep(self) -> None:
        random = Random(4)
        self.assert_sweep_matches_order(lambda: network(2, DEVICE, "softmax"), chunk(random, WIDTHS[0]),
                                        chunk(random, WIDTHS[-1]), **OPTIONS)

    def test_a_sweep_records_the_same_rates(self) -> None:
        random = Random(5)
        self.assert_sweep_matches_order(lambda: network(3, DEVICE), chunk(random, WIDTHS[0]),
                                        chunk(random, WIDTHS[-1]), record_layer=1, **OPTIONS)

    def test_a_sweep_with_alignment_noise_matches_the_layers_in_order(self) -> None:
        random = Random(6)
        self.assert_sweep_matches_order(lambda: network(4, DEVICE), chunk(random, WIDTHS[0]),
                                        chunk(random, WIDTHS[-1]), pal_noise=.05, pal_rate=.5, pal_seed=9,
                                        **OPTIONS)

    def test_a_layer_as_wide_as_a_threadgroup_takes_one_sample_to_each(self) -> None:
        widths = (5, 64, 9, 4)
        random = Random(7)
        self.assert_sweep_matches_order(lambda: network(5, DEVICE, widths=widths), chunk(random, widths[0]),
                                        chunk(random, widths[-1]), **OPTIONS)


if __name__ == "__main__":
    unittest.main()

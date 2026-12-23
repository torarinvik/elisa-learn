"""A forward pass in blocks records a layer's rates as a pass a step at a time does, and teaches nothing."""

from __future__ import annotations

from math import sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import MultilayerGLE
from elisa_learn._gpu_training import _blocks

if TYPE_CHECKING:
    from elisa_learn._types import Activation, Dynamics

# Every GPU host takes a forward pass in blocks as spans where asked to.
HAS_SPANS = BLOCK_DEVICE in ("cuda", "rocm", "metal")
# Forty steps are enough for a scan to share a neuron's steps out among four segments.
BATCH, WIDTHS, STEPS = 3, (2, 7, 5, 3), 40
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
PASSES = {"a layer at a time": _blocks._LAYER_PASSES, "wavefronts": _blocks._WAVEFRONT_PASSES}
if HAS_SPANS:
    PASSES["spans"] = _blocks._SPAN_PASSES


def inputs_of(steps: int = STEPS) -> list[list[list[float]]]:
    return [[[sin(.7 * step + sample + feature) for feature in range(WIDTHS[0])] for sample in range(BATCH)]
            for step in range(steps)]


def network(output_activation: Activation = "linear") -> MultilayerGLE:
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE, output_activation=output_activation)


def stepped(model: MultilayerGLE, record_layer: int, steps: int = STEPS) -> list[list[list[float]]]:
    """The recorded layer's rates from a pass a step at a time with silent signals."""
    silence = [[[0.0] * WIDTHS[-1] for _ in range(BATCH)] for _ in range(steps)]
    return model.run(inputs_of(steps), silence, eta=0.0, record_layer=record_layer, **INTEGRATION).tolist()


def flat(rates: list[list[list[float]]]) -> list[float]:
    return [value for step in rates for sample in step for value in sample]


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class BlockRecording(unittest.TestCase):
    def assert_same_rates(self, recorded: list[Any], expected: list[list[list[float]]],
                          message: str) -> None:
        self.assertEqual(len(flat(recorded)), len(flat(expected)), msg=message)
        for one, other in zip(flat(recorded), flat(expected)):
            self.assertAlmostEqual(one, other, places=5, msg=message)

    def test_blocks_record_the_rates_of_a_pass_a_step_at_a_time(self) -> None:
        for name, passes in PASSES.items():
            # One block for the sequence, and blocks that leave a short last one.
            for block in (STEPS, 16):
                for record_layer in (-1, 1, 0):
                    with self.subTest(passes=name, block=block, record_layer=record_layer):
                        with mock.patch.object(_blocks, "_PASSES", passes):
                            recorded = network().run_blocks(inputs_of(), block=block, record_layer=record_layer,
                                                            **INTEGRATION)
                        self.assertEqual(recorded.shape, (STEPS, BATCH, WIDTHS[record_layer % 3 + 1]))
                        self.assert_same_rates(recorded.tolist(), stepped(network(), record_layer),
                                               f"{name}, blocks of {block}, layer {record_layer}")

    def test_a_softmax_output_is_recorded_as_rates_that_sum_to_one(self) -> None:
        for name, passes in PASSES.items():
            with self.subTest(passes=name):
                with mock.patch.object(_blocks, "_PASSES", passes):
                    recorded = network("softmax").run_blocks(inputs_of(), block=STEPS, **INTEGRATION).tolist()
                self.assert_same_rates(recorded, stepped(network("softmax"), -1), name)
                for step in recorded:
                    for sample in step:
                        self.assertAlmostEqual(sum(sample), 1.0, places=5)

    def test_a_second_call_goes_on_from_where_the_first_ended(self) -> None:
        for name, passes in PASSES.items():
            with self.subTest(passes=name):
                model = network()
                with mock.patch.object(_blocks, "_PASSES", passes):
                    first = model.run_blocks(inputs_of(STEPS), block=STEPS, **INTEGRATION).tolist()
                    second = model.run_blocks(inputs_of(2 * STEPS)[STEPS:], block=STEPS, **INTEGRATION).tolist()
                self.assert_same_rates(first + second, stepped(network(), -1, 2 * STEPS), name)

    def test_no_weight_moves(self) -> None:
        model = network()
        before = model.state_dict()["layers"]
        model.run_blocks(inputs_of(), block=16, **INTEGRATION)
        for layer, kept in zip(model.state_dict()["layers"], before):
            self.assertEqual(list(layer["weights"]), list(kept["weights"]))
            self.assertEqual(list(layer["bias"]), list(kept["bias"]))

    def test_a_layer_out_of_range_and_an_empty_sequence_are_refused(self) -> None:
        with self.assertRaises(IndexError):
            network().run_blocks(inputs_of(), block=16, record_layer=3, **INTEGRATION)
        with self.assertRaises(ValueError):
            network().run_blocks([], block=16, **INTEGRATION)


if __name__ == "__main__":
    unittest.main()

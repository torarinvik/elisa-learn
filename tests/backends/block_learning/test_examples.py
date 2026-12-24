"""Training on sequences gathered from kept examples: the same, value for value, as training on those sequences."""

from __future__ import annotations

from array import array
from contextlib import nullcontext
import importlib.util
from math import sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT, held_afterwards
from elisa_learn import DeviceExamples, MultilayerGLE
from elisa_learn._gpu_training import _examples, _sequences
from elisa_learn._gpu_training._curvature import Curvature

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elisa_learn._gpu_training._examples import _Gathered
    from elisa_learn._types import Dynamics

EXAMPLES, SEQUENCES, BATCH, WIDTHS = 7, 5, 3, (2, 7, 5, 3)
# Long enough for the CUDA and ROCm hosts to take every sequence as spans, and short enough for wavefronts.
STEP_COUNTS = (70, 30)
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
SCHEDULE = [.05, .04, .03, .02, .01]
# Each sequence's examples, some named twice and some in more than one sequence.
BATCHES = [[(2 * sequence + 3 * sample) % EXAMPLES for sample in range(BATCH)] for sequence in range(SEQUENCES)]


def examples_of(steps: int, width: int, phase: float) -> list[list[list[float]]]:
    """`EXAMPLES` examples of `steps` steps, each a list of frames of `width` values."""
    return [[[.5 * sin(.3 * step + 2 * example + column + phase) for column in range(width)] for step in range(steps)]
            for example in range(EXAMPLES)]


def gathered(examples: list[list[list[float]]], batches: list[list[int]]) -> list[list[list[list[float]]]]:
    """The sequences `batches` names, as `train_sequences` takes them: each step a batch matrix of examples."""
    return [[[examples[example][step] for example in batch] for step in range(len(examples[0]))]
            for batch in batches]


def parameters(model: MultilayerGLE) -> list[float]:
    """Every weight and bias of `model`, in order."""
    return [value for layer in model.state_dict()["layers"] for name in ("weights", "bias") for value in layer[name]]


def network() -> MultilayerGLE:
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)


def trained(steps: int, kept: bool, one_call: bool, **options: object) -> tuple[list[float], list[float]]:
    """The losses of one call over every sequence and the parameters after it: from kept examples where `kept`,
    else from the same sequences gathered beforehand; on the device's one call where `one_call` and the host allows
    it, else a call per sequence."""
    model = network()
    inputs, targets = examples_of(steps, WIDTHS[0], .7), examples_of(steps, WIDTHS[-1], -.4)
    with nullcontext() if one_call else mock.patch.object(_sequences, "_in_one_call", return_value=False):
        losses = (model.train_examples(model.keep_examples(inputs, targets), BATCHES, **{**INTEGRATION, **options})
                  if kept else
                  model.train_sequences(gathered(inputs, BATCHES), gathered(targets, BATCHES),
                                        **{**INTEGRATION, **options}))
    return list(losses), parameters(model)


class HostExamples(unittest.TestCase):
    def test_kept_examples_snapshot_each_streamed_value(self) -> None:
        class Value:
            def __float__(self) -> float:
                return float(self.current)

        def rows() -> Iterator[list[list[Any]]]:
            value = Value()
            for value.current in range(3):
                yield [[value], [value]]

        packed, shape = _examples._examples_of(rows(), 1, "inputs")
        self.assertEqual(shape, (3, 2))
        self.assertEqual(list(packed), [0, 0, 1, 1, 2, 2])
        with self.assertRaisesRegex(ValueError, "shape"):
            _examples._examples_of([[[1]], [[2], [3]]], 1, "inputs")


    def test_gathered_frames_and_targets_match_reference_including_repeated_indices(self) -> None:
        steps = 5
        inputs = examples_of(steps, WIDTHS[0], .7)
        targets = examples_of(steps, WIDTHS[-1], -.4)
        host = (_examples._examples_of(inputs, WIDTHS[0], "inputs")[0],
                _examples._examples_of(targets, WIDTHS[-1], "targets")[0])
        examples = DeviceExamples(host, None, "cpu", (EXAMPLES, steps, WIDTHS[0], WIDTHS[-1]))
        batches = [[6, 0, 6], [0, 3, 1], [4, 4, 4]]
        numbers = _examples._numbers(batches, EXAMPLES, BATCH)
        for first in (0, 1):
            source = _examples._Gathered(examples, numbers, BATCH).rest(first)
            (frames, wanted), device = source.given()
            self.assertIsNone(device)
            for values, actual in ((inputs, frames), (targets, wanted)):
                expected = array("f", (item for sequence in gathered(values, batches[first:])
                                       for step in sequence for row in step for item in row))
                self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_only_successful_synchronous_calls_share_scratch_storage(self) -> None:
        examples = DeviceExamples((array("f", [1, 2]), array("f", [3, 4])), None, "cpu", (2, 1, 1, 1))

        def request(*indices: int) -> _Gathered:
            return _examples._Gathered(examples, array("I", indices), 1)

        with request(1) as outer:
            first = outer.packed()
            with self.assertRaisesRegex(RuntimeError, "already active"):
                with outer:
                    self.fail("a single request cannot own two active calls")
            with request(0) as inner:
                nested = inner.packed()
                self.assertIsNot(nested.frames, first.frames)
                self.assertIsNot(nested.wanted, first.wanted)
                self.assertEqual((first.frames[0], first.wanted[0]), (2, 4))
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with request(0) as next_call:
                second = next_call.packed()
                self.assertIs(second.frames, first.frames)
                self.assertIs(second.wanted, first.wanted)
                self.assertEqual((second.frames[0], second.wanted[0]), (1, 3))
                raise RuntimeError("interrupted")
        with request(0) as retry:
            again = retry.packed()
            self.assertIsNot(again.frames, first.frames)
            self.assertIsNot(again.wanted, first.wanted)
        with request(0, 1) as larger:
            self.assertEqual(list(larger.packed().frames), [1, 2])

    def test_invalid_example_numbers_and_shapes_leave_all_rows_untouched(self) -> None:
        from elisa_learn import _cpu

        source = array("f", range(12))
        numbers = array("I", [2, 0, 1, 2])
        output = array("f", [-1]) * 16
        for steps, batch, width in ((0, 2, 2), (2, 0, 2), (2, 2, 0), (2, 3, 2), (2, 2, 3)):
            self.assertFalse(_cpu.gather_examples(source, numbers, steps, batch, width, output))
        self.assertFalse(_cpu.gather_examples(source[:-1], numbers, 2, 2, 2, output))
        for invalid in (3, 2**32 - 1):
            numbers[-1] = invalid
            batches = memoryview(numbers).cast("B").cast("I", (2, 2))
            with self.assertRaisesRegex(ValueError, "from 0 to 2"):
                _examples._numbers(batches, 3, 2)
            self.assertFalse(_cpu.gather_examples(source, numbers, 2, 2, 2, output))
        self.assertEqual(list(output), [-1] * 16)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class KeptExamples(unittest.TestCase):
    def check_rule(self, **options: Any) -> None:
        for steps in STEP_COUNTS:
            for one_call in (True, False):
                with self.subTest(steps=steps, one_call=one_call, **options):
                    self.assertEqual(trained(steps, True, one_call, **options),
                                     trained(steps, False, one_call, **options))

    def test_plain_descent_trains_on_the_sequences_the_batches_name(self) -> None:
        self.check_rule(eta=SCHEDULE)

    def test_adam_trains_on_the_sequences_the_batches_name(self) -> None:
        self.check_rule(eta=.01, optimizer="adam", weight_decay=.1)

    def test_gauss_newton_trains_on_the_sequences_the_batches_name(self) -> None:
        self.check_rule(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=2)

    def test_a_call_resumed_after_a_refused_inversion_gathers_the_rest(self) -> None:
        # A negative damping leaves no damped factor positive definite, so the device refuses every inversion.
        made = Curvature.__init__

        def indefinite(curvature: Curvature, *arguments: Any, **keywords: Any) -> None:
            made(curvature, *arguments, **keywords)
            curvature.damping = -1.0
        with mock.patch.object(Curvature, "__init__", indefinite):
            self.check_rule(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=2)

    @unittest.skipUnless(HAS_NUMPY, "the arrays are NumPy's")
    def test_arrays_of_examples_and_of_numbers_are_taken(self) -> None:
        import numpy
        steps = STEP_COUNTS[1]
        listed = trained(steps, True, True, eta=.02)
        model = network()
        inputs = numpy.asarray(examples_of(steps, WIDTHS[0], .7), dtype=numpy.float32)
        targets = numpy.asarray(examples_of(steps, WIDTHS[-1], -.4), dtype=numpy.float32)
        kept = model.keep_examples(inputs, targets)
        self.assertIsInstance(kept, DeviceExamples)
        self.assertEqual((len(kept), kept.shape, kept.device), (EXAMPLES, (EXAMPLES, steps, 2, 3), BLOCK_DEVICE))
        # Every other column of a wider array: numbers that do not lie in one block.
        spread = numpy.repeat(numpy.asarray(BATCHES, dtype=numpy.int64), 2, axis=1)[:, ::2]
        losses = model.train_examples(kept, spread, eta=.02, **INTEGRATION)
        self.assertEqual((list(losses), parameters(model)), listed)

    def test_examples_kept_by_one_network_train_another(self) -> None:
        steps = STEP_COUNTS[1]
        kept = network().keep_examples(examples_of(steps, WIDTHS[0], .7), examples_of(steps, WIDTHS[-1], -.4))
        model = network()
        losses = model.train_examples(kept, BATCHES, eta=.02, **INTEGRATION)
        self.assertEqual((list(losses), parameters(model)), trained(steps, True, True, eta=.02))

    def test_adams_first_call_lets_go_of_the_state_from_before_its_moments(self) -> None:
        model = network()
        examples = model.keep_examples(examples_of(30, WIDTHS[0], .7), examples_of(30, WIDTHS[-1], -.4))
        model.train_examples(examples, BATCHES, eta=.01, **INTEGRATION)
        held, fresh = held_afterwards(model, lambda one: one.train_examples(
            examples, BATCHES, eta=.01, optimizer="adam", **INTEGRATION))
        self.assertEqual(held, fresh)

    def test_numbers_outside_the_examples_are_refused(self) -> None:
        model = network()
        kept = model.keep_examples(examples_of(30, WIDTHS[0], .7), examples_of(30, WIDTHS[-1], -.4))
        for batches in ([[0, 1, EXAMPLES]], [[0, -1, 2]], [[0, 1]], []):
            with self.subTest(batches=batches), self.assertRaises(ValueError):
                model.train_examples(kept, batches, eta=.01, **INTEGRATION)
        with self.assertRaises(TypeError):
            model.train_examples(kept, [[0, 1.5, 2]], eta=.01, **INTEGRATION)

    def test_the_device_keeps_a_copy_only_where_it_gathers_the_sequences(self) -> None:
        """A device copy is read only by a backend that gathers the sequences on its device; elsewhere the host
        gathers them from its own copy, and a device copy would only take memory."""
        model = network()
        kept = model.keep_examples(examples_of(30, WIDTHS[0], .7), examples_of(30, WIDTHS[-1], -.4))
        self.assertEqual(kept._kept is not None, model._gpu.trains_sequences)

    def test_the_device_gathers_the_sequences_itself(self) -> None:
        """With every sequence in one call, the device gathers them from the kept examples, so the host gathers
        none; a first-order rule and Gauss-Newton steps whose curvature the device keeps alike."""
        steps, rules = STEP_COUNTS[1], [dict(eta=SCHEDULE), dict(eta=.01, optimizer="adam", weight_decay=.1)]
        rules += [dict(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=2)] if HAS_NUMPY else []
        options: dict[str, Any]
        for options in rules:
            with self.subTest(**options):
                with mock.patch.object(_examples._Gathered, "packed", side_effect=AssertionError("gathered on the host")):
                    on_device = trained(steps, True, True, **options)
                self.assertEqual(on_device, trained(steps, False, True, **options))

    def test_the_device_refuses_a_number_past_the_kept_examples(self) -> None:
        model = network()
        kept = model.keep_examples(examples_of(30, WIDTHS[0], .7), examples_of(30, WIDTHS[-1], -.4))

        def forged(batches: list[list[int]], examples: int, batch: int) -> array[int]:
            return array("I", [EXAMPLES]) * (SEQUENCES * BATCH)
        with mock.patch.object(_examples, "_numbers", forged), self.assertRaisesRegex(RuntimeError, "kept example"):
            model.train_examples(kept, BATCHES, eta=.01, **INTEGRATION)

    def test_mismatched_examples_are_refused(self) -> None:
        model = network()
        inputs, targets = examples_of(30, WIDTHS[0], .7), examples_of(30, WIDTHS[-1], -.4)
        with self.assertRaises(ValueError):
            model.keep_examples(inputs, targets[:-1])
        with self.assertRaises(ValueError):
            model.keep_examples(inputs, examples_of(30, WIDTHS[1], -.4))
        other = MultilayerGLE.from_widths(BATCH, (3, 4, 3), seed=0, device=BLOCK_DEVICE)
        with self.assertRaises(ValueError):
            other.train_examples(model.keep_examples(inputs, targets), BATCHES, eta=.01, **INTEGRATION)
        with self.assertRaises(TypeError):
            model.train_examples((inputs, targets), BATCHES, eta=.01, **INTEGRATION)


if __name__ == "__main__":
    unittest.main()

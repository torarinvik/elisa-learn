"""Training on many independent sequences in one call: the same, to rounding, as a call per sequence."""

from __future__ import annotations

from array import array
from contextlib import nullcontext
import importlib.util
from math import sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT, held_afterwards
from elisa_learn import GLEPopulation, MultilayerGLE
from elisa_learn._gpu_training import _sequences
from elisa_learn._gpu_training._curvature import Curvature

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from elisa_learn._types import Checkpoint, Dynamics

SEQUENCES, BATCH, WIDTHS, NETWORKS = 5, 3, (2, 7, 5, 3), 3
# Long enough for the CUDA and ROCm hosts to take every sequence as spans, and short enough for wavefronts.
STEP_COUNTS = (70, 30)
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
SCHEDULE = [.05, .04, .03, .02, .01]


def sequences_of(steps: int, width: int, phase: float) -> list[list[list[list[float]]]]:
    """`SEQUENCES` sequences of `steps` steps, each a list of batch matrices of `width` columns."""
    return [[[[.5 * sin(.3 * step + 2 * sample + column + phase * (sequence + 1)) for column in range(width)]
              for sample in range(BATCH)] for step in range(steps)] for sequence in range(SEQUENCES)]


def parameters(checkpoint: Checkpoint) -> list[float]:
    """Every weight and bias of a network's checkpoint, in order."""
    return [value for layer in checkpoint["layers"] for name in ("weights", "bias") for value in layer[name]]


def trained(steps: int, one_call: bool, **options: object) -> tuple[tuple[float, ...], list[float]]:
    """The losses of one call over every sequence, and the parameters after it: the device's one call where
    `one_call` and the host allows it, else a call per sequence."""
    model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
    inputs, targets = sequences_of(steps, WIDTHS[0], .7), sequences_of(steps, WIDTHS[-1], -.4)
    with nullcontext() if one_call else mock.patch.object(_sequences, "_in_one_call", return_value=False):
        model.reset_state()
        losses = model.train_sequences(inputs, targets, **{**INTEGRATION, **options})
    return losses, parameters(model.state_dict())


def population_trained(steps: int, one_call: bool,
                       **options: object) -> tuple[tuple[tuple[float, ...], ...], list[list[float]]]:
    """The losses of one call of a population over every network's own sequences, and each network's parameters
    after it, as `trained` takes them."""
    members = [MultilayerGLE.from_widths(BATCH, WIDTHS, seed=seed) for seed in range(NETWORKS)]
    population = GLEPopulation(members, device=BLOCK_DEVICE)
    inputs = [sequences_of(steps, WIDTHS[0], .7 + network) for network in range(NETWORKS)]
    targets = [sequences_of(steps, WIDTHS[-1], -.4 - network) for network in range(NETWORKS)]
    with nullcontext() if one_call else mock.patch.object(_sequences, "_in_one_call", return_value=False):
        losses = population.train_sequences(inputs, targets, **{**INTEGRATION, **options})
    return losses, [parameters(checkpoint) for checkpoint in population.state_dicts()]


def alone_trained(steps: int, **options: object) -> list[tuple[tuple[float, ...], list[float]]]:
    """What each network of `population_trained`'s population comes to when it trains alone."""
    results = []
    for network in range(NETWORKS):
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=network, device=BLOCK_DEVICE)
        losses = model.train_sequences(sequences_of(steps, WIDTHS[0], .7 + network),
                                       sequences_of(steps, WIDTHS[-1], -.4 - network), **{**INTEGRATION, **options})
        results.append((losses, parameters(model.state_dict())))
    return results


class SequencePacking(unittest.TestCase):
    def test_snapshots_each_yield_before_reusing_storage(self) -> None:
        def blocks(shape: tuple[int, ...]) -> Iterator[memoryview[float]]:
            storage = array("f", [0, 0])
            for i in range(3):
                storage[0], storage[1] = i, -i
                yield memoryview(storage).cast("B").cast("f", shape)

        for networks, shape, count in ((1, (1, 1, 2), 3), (3, (1, 1, 1, 2), 1)):
            result = _sequences._networks_sequences(blocks(shape), networks, 1, 2, "inputs")
            self.assertEqual(result, (array("f", [0, 0, 1, -1, 2, -2]), count, 1))

    def test_stream_releases_each_view_before_resizing(self) -> None:
        def blocks(shape: tuple[int, ...]) -> Iterator[memoryview[float]]:
            storage = array("f")
            for i in range(2):
                storage.extend([i, i + 1])
                yield memoryview(storage).cast("B").cast("f", shape)
                del storage[:]

        for networks, shape in ((1, (1, 1, 2)), (2, (1, 1, 1, 2))):
            values, _, _ = _sequences._networks_sequences(blocks(shape), networks, 1, 2, "inputs")
            self.assertEqual(list(values), [0, 1, 1, 2])

    def test_mixed_network_representations_and_inconsistent_steps(self) -> None:
        packed = memoryview(array("f", [1, 2])).cast("B").cast("f", (1, 1, 1, 2))
        nested = [[array("f", [3, 4])]]
        for networks, expected in (((packed, nested), [1, 2, 3, 4]), ((nested, packed), [3, 4, 1, 2])):
            result = _sequences._networks_sequences(iter(networks), 2, 1, 2, "inputs")
            self.assertEqual(result, (array("f", expected), 1, 1))
        with self.assertRaisesRegex(ValueError, "same steps"):
            _sequences._networks_sequences([packed, [nested[0] * 2]], 2, 1, 2, "inputs")
        with self.assertRaisesRegex(ValueError, "same steps"):
            _sequences._sequence_of([nested[0], nested[0] * 2], 1, 2, "inputs")


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class Sequences(unittest.TestCase):
    def assert_close(self, one: Sequence[float], other: Sequence[float], places: int, message: str) -> None:
        self.assertEqual(len(one), len(other), msg=message)
        for left, right in zip(one, other):
            self.assertAlmostEqual(left, right, places=places, msg=message)

    def check_rule(self, **options: Any) -> None:
        for steps in STEP_COUNTS:
            with self.subTest(steps=steps, **options):
                losses, weights = trained(steps, True, **options)
                expected_losses, expected_weights = trained(steps, False, **options)
                self.assertEqual(len(losses), SEQUENCES)
                self.assert_close(losses, expected_losses, 5, "losses")
                self.assert_close(weights, expected_weights, 5, "parameters")

    def test_plain_descent_follows_a_schedule_of_rates(self) -> None:
        self.check_rule(eta=SCHEDULE)

    def test_momentum_carries_its_velocity_from_sequence_to_sequence(self) -> None:
        self.check_rule(eta=.01, momentum=.9)

    def test_adam_counts_a_step_per_sequence(self) -> None:
        self.check_rule(eta=.01, optimizer="adam", weight_decay=.1)

    def test_gauss_newton_probes_and_inverts_on_schedule(self) -> None:
        for probe_every in (1, 2, 4):
            self.check_rule(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=probe_every)

    def test_gauss_newton_inverts_after_every_invert_every_probes(self) -> None:
        for probe_every, invert_every in ((1, 2), (1, 3), (2, 2)):
            self.check_rule(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=probe_every,
                            invert_every=invert_every)

    def test_gauss_newton_inverts_diagonal_blocks_on_schedule(self) -> None:
        self.check_rule(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=2, curvature_block=2)

    def test_gauss_newton_with_half_precision_products_steps_as_a_call_per_sequence_does(self) -> None:
        self.check_rule(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=2, matrix_precision="half")

    def test_the_empirical_fisher_folds_the_blocks_own_gradient_on_schedule(self) -> None:
        """The block's own gradient makes factors of low rank at first, whose inverses under a small damping magnify
        the rounding by which one call's products differ from a call per sequence's; a damping of .1 keeps that
        within the places compared, while a fold out of schedule still moves the parameters far beyond them."""
        for probe_every, invert_every in ((1, 1), (2, 1), (1, 2)):
            self.check_rule(eta=[1.0, .8, .6, .4, .2], optimizer="empirical_fisher", damping=.1,
                            probe_every=probe_every, invert_every=invert_every)

    def test_the_device_refuses_a_curvature_it_does_not_know(self) -> None:
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        inputs, targets = sequences_of(30, WIDTHS[0], .7), sequences_of(30, WIDTHS[-1], -.4)
        with mock.patch.dict(_sequences._CURVATURES, empirical_fisher=7), \
                self.assertRaisesRegex(RuntimeError, "known curvature"):
            model.train_sequences(inputs, targets, eta=1.0, optimizer="empirical_fisher", **INTEGRATION)

    def test_the_device_takes_every_sequence_in_one_call(self) -> None:
        """Every backend with block kernels takes a first-order rule's sequences, and Gauss-Newton steps whose
        curvature it keeps, in one call of its own, so none falls back to a call per sequence."""
        rules = [dict(eta=.01, optimizer="adam"), dict(eta=SCHEDULE, matrix_precision="half")]
        rules += [dict(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=2),
                  dict(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=1, invert_every=2),
                  dict(eta=[1.0, .8, .6, .4, .2], optimizer="empirical_fisher", probe_every=1)] \
            if HAS_NUMPY else []
        options: dict[str, Any]
        for options in rules:
            with self.subTest(**options), \
                    mock.patch.object(_sequences, "_one_by_one", side_effect=AssertionError("a call per sequence")), \
                    mock.patch.object(_sequences, "_device_call", wraps=_sequences._device_call) as calls:
                losses, _ = trained(STEP_COUNTS[1], True, **options)
                self.assertEqual((calls.call_count, len(losses)), (1, SEQUENCES))

    def test_the_host_inverts_what_the_device_refuses_and_the_device_goes_on(self) -> None:
        # A negative damping leaves no damped factor positive definite, so the device refuses every inversion.
        made = Curvature.__init__

        def indefinite(curvature: Curvature, *arguments: Any, **keywords: Any) -> None:
            made(curvature, *arguments, **keywords)
            curvature.damping = -1.0
        for invert_every in (1, 2):
            with mock.patch.object(Curvature, "__init__", indefinite), \
                    mock.patch.object(_sequences, "_device_call", wraps=_sequences._device_call) as calls:
                self.check_rule(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=1,
                                invert_every=invert_every)
            self.assertGreater(calls.call_count, len(STEP_COUNTS))

    @unittest.skipUnless(HAS_NUMPY, "the arrays are NumPy's")
    def test_a_block_of_sequences_is_read_where_it_lies(self) -> None:
        import numpy
        steps = STEP_COUNTS[0]
        listed = trained(steps, True, eta=.02)
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        inputs = numpy.asarray(sequences_of(steps, WIDTHS[0], .7), dtype=numpy.float32)
        targets = numpy.asarray(sequences_of(steps, WIDTHS[-1], -.4), dtype=numpy.float32)
        model.reset_state()
        losses = model.train_sequences(inputs, targets, eta=.02, **INTEGRATION)
        self.assertEqual(list(losses), list(listed[0]))
        self.assertEqual(parameters(model.state_dict()), listed[1])

    def test_each_network_of_a_population_trains_as_it_would_alone(self) -> None:
        steps = STEP_COUNTS[0]
        options: dict[str, Any]
        for options in (dict(eta=.01, optimizer="adam"),
                        dict(eta=[1.0, .8, .6, .4, .2], optimizer="gauss_newton", probe_every=2),
                        dict(eta=[1.0, .8, .6, .4, .2], optimizer="empirical_fisher", probe_every=2)):
            with self.subTest(**options):
                losses, weights = population_trained(steps, True, **options)
                self.assertEqual(len(losses), SEQUENCES)
                for network, (alone_losses, alone_weights) in enumerate(alone_trained(steps, **options)):
                    self.assert_close([each[network] for each in losses], alone_losses, 5, "losses")
                    self.assert_close(weights[network], alone_weights, 5, "parameters")
                fallback_losses, fallback_weights = population_trained(steps, False, **options)
                for one, other in zip(losses, fallback_losses):
                    self.assert_close(one, other, 5, "losses of a call per sequence")
                for one, other in zip(weights, fallback_weights):
                    self.assert_close(one, other, 5, "parameters of a call per sequence")

    def test_adams_first_call_lets_go_of_the_state_from_before_its_moments(self) -> None:
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        inputs, targets = sequences_of(30, WIDTHS[0], .7), sequences_of(30, WIDTHS[-1], -.4)
        model.train_sequences(inputs, targets, eta=.01, **INTEGRATION)
        held, fresh = held_afterwards(model, lambda one: one.train_sequences(
            inputs, targets, eta=.01, optimizer="adam", **INTEGRATION))
        self.assertEqual(held, fresh)

    def test_the_device_refuses_a_buffer_that_does_not_fit_the_call(self) -> None:
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        inputs, targets = sequences_of(30, WIDTHS[0], .7), sequences_of(30, WIDTHS[-1], -.4)

        def short(eta: float, sequences: int) -> tuple[float, array[float]]:
            return eta, array("f", [1.0]) * (sequences - 1)
        with mock.patch.object(_sequences, "_rates", short), \
                self.assertRaisesRegex(RuntimeError, "share of the learning rate"):
            model.train_sequences(inputs, targets, eta=.01, **INTEGRATION)

    def test_mismatched_sequences_are_refused(self) -> None:
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        inputs, targets = sequences_of(30, WIDTHS[0], .7), sequences_of(30, WIDTHS[-1], -.4)
        with self.assertRaises(ValueError):
            model.train_sequences(inputs, targets[:-1], eta=.01, **INTEGRATION)
        with self.assertRaises(ValueError):
            model.train_sequences(inputs, targets, eta=SCHEDULE[:-1], **INTEGRATION)


if __name__ == "__main__":
    unittest.main()

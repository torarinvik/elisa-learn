"""Half-precision matrix products in block learning: they learn as single-precision ones do, to half precision, and
the forward pass's products, which split each layer's inputs in two halves, keep the inputs to single precision; in
plain half precision they read the inputs rounded alone. Only spans take matrix products, so every test here asks for
spans and checks that the backend took them."""

from __future__ import annotations

from math import frexp, ldexp, sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import GLEPopulation, MultilayerGLE, _sequence_buffer
from elisa_learn._gpu_training import _blocks

if TYPE_CHECKING:
    from elisa_learn._gpu_training._gpu import GPUTraining
    from elisa_learn._types import Checkpoint, Dynamics
    from elisa_learn._types import MatrixPrecision as Precision

# Eighty steps make a whole-sequence block long enough to run as a span.
BATCH, WIDTHS, STEPS = 4, (3, 48, 32, 5), 80
# Five layers of unequal widths with the same inputs and outputs, whose credits take turns at two stretches of the
# tape of credits where the reverse takes each layer's gradient at once.
DEEP_WIDTHS = (3, 48, 24, 40, 16, 5)
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
# A half-precision operand keeps eleven significant bits, so sums of products agree to about one part in a thousand.
RELATIVE = 5e-3
# Split inputs' two halves keep twenty-two, so where the weights fit in one half, the forward pass's products differ
# from single-precision ones by little more than the order in which their terms are summed.
SPLIT_RELATIVE = 2e-6
# The significant bits of a half.
HALF_BITS = 11
HALF_PRECISIONS: tuple[Precision, ...] = ("half", "plain_half")
# Narrow layers over a short span: layers of at most sixteen outputs, whose widths are no multiple of eight, and a
# block of eighty-five rows of five samples over seventeen steps. Every product's inner sum, over a layer's inputs, an
# upper layer's outputs or the block's rows, then ends a few terms past the last multiple of eight.
NARROW_BATCH, NARROW_WIDTHS, SHORT_STEPS = 5, (5, 7, 3), 17


# Operands this small are subnormal in half precision, where only a few bits remain, unless scaled up first.
TINY = 1e-6
# Where the spans keep the narrowed halves of each layer's inputs: each layer's own, or one region every layer shares.
INPUT_HALVES = {"kept": _blocks._KEPT_INPUT_HALVES, "shared": _blocks._SHARED_INPUT_HALVES}


def inputs_of(network: int = 0, size: float = 1., steps: int = STEPS, width: int = WIDTHS[0],
              batch: int = BATCH) -> list[list[list[float]]]:
    return [[[size * sin(.7 * step + sample + feature + network) for feature in range(width)]
             for sample in range(batch)] for step in range(steps)]


def targets_of(network: int = 0, size: float = 1., steps: int = STEPS, width: int = WIDTHS[-1],
               batch: int = BATCH) -> list[list[list[float]]]:
    return [[[size * .5 * sin(.3 * step + 2 * sample + output - network) for output in range(width)]
             for sample in range(batch)] for step in range(steps)]


def parameters(checkpoint: Checkpoint) -> list[float]:
    """Every weight and bias of one network's checkpoint, in order."""
    return [value for layer in checkpoint["layers"] for name in ("weights", "bias") for value in layer[name]]


def held_by_halves(checkpoint: Checkpoint) -> Checkpoint:
    """The checkpoint with every weight rounded to the significant bits of a half, so that half precision, scaled
    by a power of two, holds each one exactly."""
    def rounded(value: float) -> float:
        fraction, exponent = frexp(value)
        return ldexp(round(ldexp(fraction, HALF_BITS)), exponent - HALF_BITS)
    return {**checkpoint, "layers": [{**layer, "weights": [rounded(value) for value in layer["weights"]]}
                                     for layer in checkpoint["layers"]]}


def spanned(gpu: GPUTraining | None) -> None:
    """Fails unless the backend's last call ran its blocks as spans, so that no test here passes on passes that
    take no matrix products."""
    assert gpu is not None
    if gpu.settled_passes != _blocks._SPAN_PASSES:
        raise AssertionError(f"asked for spans, the backend took passes {gpu.settled_passes}")


def trained(matrix_precision: Precision, size: float = 1., widths: tuple[int, ...] = WIDTHS,
            **choice: Any) -> tuple[list[float], list[float]]:
    """A network of `widths`' losses and parameters after three whole-sequence updates with products in
    `matrix_precision`, on inputs and targets `size` times the usual."""
    model, losses = MultilayerGLE.from_widths(BATCH, widths, seed=0, device=BLOCK_DEVICE), []
    for _ in range(3):
        model.reset_state()
        losses.append(model.train_blocks(inputs_of(size=size), targets_of(size=size), block=STEPS, boundary="zero",
                                         matrix_precision=matrix_precision, **choice, **INTEGRATION))
        spanned(model._gpu)
    return losses, parameters(model.state_dict())


def recorded(checkpoint: Checkpoint, matrix_precision: Precision, layer: int, size: float = 1.,
             steps: int = STEPS) -> list[float]:
    """Layer `layer`'s rates over one block of a forward pass from `checkpoint` with products in
    `matrix_precision`, on inputs `size` times the usual over `steps` steps."""
    model, first = MultilayerGLE.from_state_dict(checkpoint, device=BLOCK_DEVICE), checkpoint["layers"][0]
    rates = model.run_blocks(inputs_of(size=size, steps=steps, width=first["inputs"], batch=first["batch"]),
                             block=steps, record_layer=layer, matrix_precision=matrix_precision, **INTEGRATION)
    spanned(model._gpu)
    return [value for step in rates.tolist() for sample in step for value in sample]


def stepped(checkpoint: Checkpoint, matrix_precision: Precision, steps: int) -> tuple[list[float], list[float]]:
    """The loss of one whole-sequence update of plain descent from `checkpoint` with products in
    `matrix_precision`, over `steps` steps, and how far the update moved each parameter."""
    model = MultilayerGLE.from_state_dict(checkpoint, device=BLOCK_DEVICE)
    first, last = checkpoint["layers"][0], checkpoint["layers"][-1]
    loss = model.train_blocks(inputs_of(steps=steps, width=first["inputs"], batch=first["batch"]),
                              targets_of(steps=steps, width=last["outputs"], batch=first["batch"]), block=steps,
                              boundary="zero", optimizer="sgd", eta=.02, matrix_precision=matrix_precision,
                              **INTEGRATION)
    spanned(model._gpu)
    return [loss], [after - before for after, before in zip(parameters(model.state_dict()), parameters(checkpoint))]


def taped_gradients(networks: int, matrix_precision: Precision, calls: tuple[int, ...]) -> list[list[float]]:
    """Each network's gradient after `calls`, the phases of one call after another, on the deep networks of a
    population of `networks`, or of a lone network where that is one, with products in `matrix_precision`."""
    settings = _blocks._settings(STEPS, "zero", .99, 0.0, None, 0.0, INTEGRATION["dt"], matrix_precision)
    first, last = DEEP_WIDTHS[0], DEEP_WIDTHS[-1]
    if networks == 1:
        owner = MultilayerGLE.from_widths(BATCH, DEEP_WIDTHS, seed=0, device=BLOCK_DEVICE)
        frames = _sequence_buffer(inputs_of(width=first), BATCH, first, "inputs")
        wanted = _sequence_buffer(targets_of(width=last), BATCH, last, "targets")
    else:
        owner = GLEPopulation.from_widths(networks, BATCH, DEEP_WIDTHS, seed=0, device=BLOCK_DEVICE)
        frames = owner._packed([inputs_of(network, width=first) for network in range(networks)], first, "inputs")
        wanted = owner._packed([targets_of(network, width=last) for network in range(networks)], last, "targets")
    for phases in calls:
        owner._gpu.run_blocks(frames, wanted, BATCH, STEPS, (*INTEGRATION.values(), 0.0, 1.0),
                              _blocks._plan(settings, phases, False))
        spanned(owner._gpu)
    return [list(owner._gpu.gradient(network)) for network in range(networks)]


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class MatrixPrecision(unittest.TestCase):
    def setUp(self) -> None:
        patched = mock.patch.object(_blocks, "_PASSES", _blocks._SPAN_PASSES)
        patched.start()
        self.addCleanup(patched.stop)

    def assert_close(self, one: list[float], other: list[float], message: str, relative: float = RELATIVE) -> None:
        """Each pair of values within `relative` of the larger of the pair's values and the largest value."""
        self.assertEqual(len(one), len(other), msg=message)
        largest = max(abs(value) for value in one + other)
        for left, right in zip(one, other):
            self.assertLessEqual(abs(left - right), relative * max(abs(left), abs(right), largest), msg=message)

    def test_half_products_learn_as_single_products(self) -> None:
        """Plain descent and Adam, whose steps follow the gradient's size and its direction, in half precision and in
        plain half precision."""
        cases: list[tuple[Precision, dict[str, Any]]] = [
            (precision, choice) for precision in HALF_PRECISIONS
            for choice in (dict(optimizer="sgd", eta=.02), dict(optimizer="adam", eta=.01))]
        for precision, choice in cases:
            with self.subTest(precision=precision, **choice):
                losses, weights = trained(precision, **choice)
                expected_losses, expected_weights = trained("single", **choice)
                self.assert_close(losses, expected_losses, "losses")
                self.assert_close(weights, expected_weights, "parameters")

    def test_a_deep_network_of_unequal_layers_learns_with_half_products_as_with_single_products(self) -> None:
        """Half products narrow each layer's credits as they carry them down, from the stretch of the tape the layer
        takes its turn at, and the layer's gradient reads them before the layer two below takes that stretch. Plain
        descent's step follows the gradient's size, so it shows a gradient read from credits written over, or from
        inputs narrowed for another layer where every layer's share one region."""
        expected_losses, expected_weights = trained("single", widths=DEEP_WIDTHS, optimizer="sgd", eta=.02)
        cases: list[tuple[tuple[str, Any], Precision]] = [(each, precision) for each in INPUT_HALVES.items()
                                                          for precision in HALF_PRECISIONS]
        for (layout, input_halves), precision in cases:
            with self.subTest(input_halves=layout, precision=precision), \
                    mock.patch.object(_blocks, "_INPUT_HALVES", input_halves):
                losses, weights = trained(precision, widths=DEEP_WIDTHS, optimizer="sgd", eta=.02)
                self.assert_close(losses, expected_losses, "losses")
                self.assert_close(weights, expected_weights, "parameters")

    def test_a_gradient_narrows_its_inputs_anew_into_the_halves_the_forward_pass_left(self) -> None:
        """A call that reverses without taping narrows every layer's inputs anew from the tape of rates, and so does
        one that tapes where every layer's narrowed inputs share one region, all but the last layer's of a lone
        network, which are still where the forward pass left them. Narrowed by the same power of two, they are the
        same halves: a call that tapes and reverses leaves the gradient a call that only tapes and one that reverses
        after it leave, whether each layer keeps its narrowed inputs or every layer's share one region."""
        credit = _blocks._REVERSE | _blocks._GRADIENT
        cases: list[tuple[tuple[str, Any], int, Precision]] = [
            (each, networks, precision) for each in INPUT_HALVES.items() for networks in (1, 2)
            for precision in HALF_PRECISIONS]
        for (layout, input_halves), networks, precision in cases:
            with self.subTest(input_halves=layout, networks=networks, precision=precision), \
                    mock.patch.object(_blocks, "_INPUT_HALVES", input_halves):
                together = taped_gradients(networks, precision, (_blocks._TAPE | credit,))
                separate = taped_gradients(networks, precision, (_blocks._TAPE, credit))
                self.assertTrue(all(any(gradient) for gradient in together))
                self.assertEqual([len(gradient) for gradient in separate], [len(gradient) for gradient in together])
                # The first few values that differ, rather than a diff of every value, which takes minutes.
                differing = [(network, place, apart, joint)
                             for network, (left, right) in enumerate(zip(separate, together))
                             for place, (apart, joint) in enumerate(zip(left, right)) if apart != joint]
                self.assertEqual(differing[:4], [], f"{len(differing)} values differ")

    def test_half_products_round_their_operands(self) -> None:
        """Half and plain half precision each read rounded operands, so neither learns exactly as single precision
        does: a backend that took them as single precision would."""
        expected = trained("single", optimizer="sgd", eta=.02)
        for precision in HALF_PRECISIONS:
            with self.subTest(precision=precision):
                self.assertNotEqual(trained(precision, optimizer="sgd", eta=.02)[1], expected[1])

    def test_tiny_operands_keep_their_digits(self) -> None:
        """Each operand is scaled by a power of two before it is narrowed, so tiny rates and credits keep as many
        bits as larger ones. The gradients are products of two tiny factors, so the learning rate grows by the
        inverse of their size to take steps of the usual length, each in proportion to its gradient."""
        choice: dict[str, Any] = dict(optimizer="sgd", eta=.02 / TINY ** 2)
        losses, weights = trained("half", TINY, **choice)
        expected_losses, expected_weights = trained("single", TINY, **choice)
        self.assert_close(losses, expected_losses, "losses")
        self.assert_close(weights, expected_weights, "parameters")

    def test_a_forward_pass_with_half_products_records_the_rates_of_single_products(self) -> None:
        """Every product of a forward pass splits its inputs, so with weights that halves hold exactly, the rates
        agree far more closely than the eleven bits of one half would allow, for tiny inputs as for usual ones."""
        checkpoint = held_by_halves(MultilayerGLE.from_widths(BATCH, WIDTHS, seed=1).state_dict())
        for size, layer in ((1., 1), (1., 2), (TINY, 2)):
            with self.subTest(size=size, layer=layer):
                self.assert_close(recorded(checkpoint, "half", layer, size), recorded(checkpoint, "single", layer, size),
                                  "rates", SPLIT_RELATIVE)

    def test_a_forward_pass_in_plain_half_precision_records_rates_rounded_to_half_precision(self) -> None:
        """Plain half precision reads each layer's inputs rounded to one half, so the rates agree with single
        precision's to half precision, but not to the split inputs' twenty-two bits."""
        checkpoint = held_by_halves(MultilayerGLE.from_widths(BATCH, WIDTHS, seed=1).state_dict())
        plain, single = recorded(checkpoint, "plain_half", 2), recorded(checkpoint, "single", 2)
        self.assert_close(plain, single, "rates")
        largest = max(abs(value) for value in plain + single)
        self.assertGreater(max(abs(left - right) for left, right in zip(plain, single)), SPLIT_RELATIVE * largest)

    def test_narrow_layers_over_a_short_span_sum_every_term(self) -> None:
        """Narrowing scales each operand so that its largest magnitude lies between a quarter and a half of a half's
        largest value, so that the terms of a forward product reach hundreds of millions, far past what a half
        holds, and the sum must take every one in single precision. Layers of few outputs over a short span, whose
        inputs are no multiple of eight, end each sum a few terms past the last multiple of eight; each must come
        out finite and as close to single precision's as the precision allows."""
        checkpoint = held_by_halves(MultilayerGLE.from_widths(NARROW_BATCH, NARROW_WIDTHS, seed=3).state_dict())
        for precision, relative in zip(HALF_PRECISIONS, (SPLIT_RELATIVE, RELATIVE)):
            for layer in range(len(NARROW_WIDTHS) - 1):
                with self.subTest(precision=precision, layer=layer):
                    self.assert_close(recorded(checkpoint, precision, layer, steps=SHORT_STEPS),
                                      recorded(checkpoint, "single", layer, steps=SHORT_STEPS), "rates", relative)

    def test_narrow_layers_over_a_short_span_learn_as_single_products(self) -> None:
        """A block of plain descent through the same narrow layers takes every product a span has: the forward's,
        the reverse's, which carries the credits of three outputs down through their weights, and the gradient's,
        which sums over the block's eighty-five rows. Each comes out finite, so the update moves each parameter as
        single precision's does, to half precision."""
        checkpoint = held_by_halves(MultilayerGLE.from_widths(NARROW_BATCH, NARROW_WIDTHS, seed=3).state_dict())
        expected_loss, expected_steps = stepped(checkpoint, "single", SHORT_STEPS)
        for precision in HALF_PRECISIONS:
            with self.subTest(precision=precision):
                loss, steps = stepped(checkpoint, precision, SHORT_STEPS)
                self.assert_close(loss, expected_loss, "loss")
                self.assert_close(steps, expected_steps, "steps")

    def test_each_network_of_a_population_takes_the_precision_it_is_given(self) -> None:
        results = []
        for matrix_precision in ("half", "single"):
            population = GLEPopulation.from_widths(2, BATCH, WIDTHS, seed=2, device=BLOCK_DEVICE)
            losses = population.train_blocks([inputs_of(0), inputs_of(1)], [targets_of(0), targets_of(1)], block=STEPS,
                                             boundary="zero", optimizer="sgd", eta=.02,
                                             matrix_precision=matrix_precision, **INTEGRATION)
            spanned(population._gpu)
            results.append(list(losses))
        self.assert_close(*results, "losses")

    def test_an_unknown_precision_is_refused(self) -> None:
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        with self.assertRaisesRegex(ValueError, "matrix_precision"):
            model.train_blocks(inputs_of(), targets_of(), block=STEPS, eta=.02, matrix_precision="double",
                               **INTEGRATION)


if __name__ == "__main__":
    unittest.main()

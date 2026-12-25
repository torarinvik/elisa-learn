"""Rates kept as halves on a span's tape: blocks learn as they do with every rate kept in single precision, to half
precision, and the option is refused, with every need it lacks named, where it cannot apply. Only spans keep their
rates as halves, so every test that learns with them asks for spans and checks that the backend took them."""

from __future__ import annotations

from math import sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import GLEPopulation, MultilayerGLE
from elisa_learn._gpu_training import _blocks

if TYPE_CHECKING:
    from elisa_learn._gpu_training._gpu import GPUTraining
    from elisa_learn._types import Checkpoint, Dynamics, MatrixPrecision, TapePrecision

# Eighty steps make a whole-sequence block long enough to run as a span; sixteen are too few.
BATCH, WIDTHS, STEPS, TOO_FEW_STEPS = 4, (3, 48, 32, 5), 80, 16
SEQUENCES = 3
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
# A half keeps eleven significant bits, so what rates rounded to halves change agrees to about one part in a thousand.
RELATIVE = 5e-3
KEEPS_HALF_RATES = BLOCK_DEVICE in ("cuda", "rocm")
NO_HALF_RATES = f"{BLOCK_DEVICE} keeps a span's rates in single precision"
# Plain descent and Adam, whose steps follow the gradient's size and its direction.
OPTIMIZERS = (dict(optimizer="sgd", eta=.02), dict(optimizer="adam", eta=.01))


def inputs_of(network: int = 0, steps: int = STEPS) -> list[list[list[float]]]:
    return [[[sin(.7 * step + sample + feature + network) for feature in range(WIDTHS[0])]
             for sample in range(BATCH)] for step in range(steps)]


def targets_of(network: int = 0, steps: int = STEPS) -> list[list[list[float]]]:
    return [[[.5 * sin(.3 * step + 2 * sample + output - network) for output in range(WIDTHS[-1])]
             for sample in range(BATCH)] for step in range(steps)]


def parameters(checkpoint: Checkpoint) -> list[float]:
    """Every weight and bias of one network's checkpoint, in order."""
    return [value for layer in checkpoint["layers"] for name in ("weights", "bias") for value in layer[name]]


def spanned(gpu: GPUTraining | None) -> None:
    """Fails unless the backend's last call ran its blocks as spans, the only blocks that keep their rates as
    halves."""
    assert gpu is not None
    if gpu.settled_passes != _blocks._SPAN_PASSES:
        raise AssertionError(f"asked for spans, the backend took passes {gpu.settled_passes}")


def trained(matrix_precision: MatrixPrecision, tape_precision: TapePrecision,
            **choice: Any) -> tuple[list[float], list[float]]:
    """A network's losses and parameters after three whole-sequence updates with products in `matrix_precision`
    and rates kept in `tape_precision`."""
    model, losses = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE), []
    for _ in range(3):
        model.reset_state()
        losses.append(model.train_blocks(inputs_of(), targets_of(), block=STEPS, boundary="zero",
                                         matrix_precision=matrix_precision, tape_precision=tape_precision, **choice,
                                         **INTEGRATION))
        spanned(model._gpu)
    return losses, parameters(model.state_dict())


def population_trained(tape_precision: TapePrecision) -> tuple[list[float], list[float]]:
    """The losses of each network of a population of two, and their parameters, after one whole-sequence update
    with plain half products and rates kept in `tape_precision`."""
    population = GLEPopulation.from_widths(2, BATCH, WIDTHS, seed=2, device=BLOCK_DEVICE)
    losses = population.train_blocks([inputs_of(0), inputs_of(1)], [targets_of(0), targets_of(1)], block=STEPS,
                                     boundary="zero", optimizer="sgd", eta=.02, matrix_precision="plain_half",
                                     tape_precision=tape_precision, **INTEGRATION)
    spanned(population._gpu)
    return list(losses), [value for checkpoint in population.state_dicts() for value in parameters(checkpoint)]


def sequences_trained(tape_precision: TapePrecision) -> tuple[list[float], list[float]]:
    """The losses of one call over `SEQUENCES` sequences with plain half products and rates kept in
    `tape_precision`, and the parameters after it. The call settles its passes on the device, so it leaves the
    backend no passes to check; the test checks that the rounded rates change what it learns instead."""
    model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
    losses = model.train_sequences([inputs_of(sequence) for sequence in range(SEQUENCES)],
                                   [targets_of(sequence) for sequence in range(SEQUENCES)], optimizer="sgd", eta=.02,
                                   matrix_precision="plain_half", tape_precision=tape_precision, **INTEGRATION)
    return list(losses), parameters(model.state_dict())


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class HalfTape(unittest.TestCase):
    def setUp(self) -> None:
        patched = mock.patch.object(_blocks, "_PASSES", _blocks._SPAN_PASSES)
        patched.start()
        self.addCleanup(patched.stop)

    def assert_close(self, one: list[float], other: list[float], message: object) -> None:
        """Each pair of values within `RELATIVE` of the larger of the pair's values and the largest value."""
        self.assertEqual(len(one), len(other), msg=message)
        largest = max(abs(value) for value in one + other)
        for left, right in zip(one, other):
            self.assertLessEqual(abs(left - right), RELATIVE * max(abs(left), abs(right), largest), msg=message)

    def refusal(self, **options: int | str) -> str:
        """The message of the ValueError that one update with `options` raises."""
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        steps: Any = options.get("block", STEPS)
        with self.assertRaises(ValueError) as raised:
            model.train_blocks(inputs_of(steps=steps), targets_of(steps=steps), **{"block": STEPS, "eta": .02,
                                                                                   **options, **INTEGRATION})
        return str(raised.exception)

    @unittest.skipUnless(KEEPS_HALF_RATES, NO_HALF_RATES)
    def test_rates_kept_as_halves_learn_as_rates_kept_in_single_precision(self) -> None:
        precisions: tuple[MatrixPrecision, ...] = ("half", "plain_half")
        cases: list[tuple[MatrixPrecision, dict[str, Any]]] = [(precision, choice) for precision in precisions
                                                               for choice in OPTIMIZERS]
        for precision, choice in cases:
            with self.subTest(matrix_precision=precision, **choice):
                losses, weights = trained(precision, "half", **choice)
                expected_losses, expected_weights = trained(precision, "single", **choice)
                self.assert_close(losses, expected_losses, "losses")
                self.assert_close(weights, expected_weights, "parameters")

    @unittest.skipUnless(KEEPS_HALF_RATES, NO_HALF_RATES)
    def test_rates_kept_as_halves_are_rounded(self) -> None:
        """The reverse reads each rate's slope and each output's distance to its target from the rounded rates, so
        the network does not learn exactly as with rates kept in single precision: a backend that kept them in single
        precision would."""
        rounded = trained("plain_half", "half", optimizer="sgd", eta=.02)[1]
        self.assertNotEqual(rounded, trained("plain_half", "single", optimizer="sgd", eta=.02)[1])

    @unittest.skipUnless(KEEPS_HALF_RATES, NO_HALF_RATES)
    def test_each_network_of_a_population_keeps_its_own_rates_as_halves(self) -> None:
        """Each network's halves lie on its own stretch of the tape; a network that read another's would learn far
        from what it learns with its rates in single precision."""
        losses, weights = population_trained("half")
        expected_losses, expected_weights = population_trained("single")
        self.assert_close(losses, expected_losses, "losses")
        self.assert_close(weights, expected_weights, "parameters")

    @unittest.skipUnless(KEEPS_HALF_RATES, NO_HALF_RATES)
    def test_many_sequences_in_one_call_keep_their_rates_as_halves(self) -> None:
        losses, weights = sequences_trained("half")
        expected_losses, expected_weights = sequences_trained("single")
        self.assertNotEqual(weights, expected_weights)
        self.assert_close(losses, expected_losses, "losses")
        self.assert_close(weights, expected_weights, "parameters")

    def test_an_unknown_tape_precision_is_refused(self) -> None:
        self.assertIn("tape_precision", self.refusal(matrix_precision="half", tape_precision="double"))

    def test_half_rates_name_every_need_the_call_lacks(self) -> None:
        """Neither single-precision products nor blocks too short for spans can keep them, and Metal never does. A plan that no
        device can follow is refused before the device is asked."""
        lacking: tuple[dict[str, int | str], ...] = ({"matrix_precision": "single"}, {"matrix_precision": "half", "passes": _blocks._LAYER_PASSES},
                                                     {"matrix_precision": "half", "block": TOO_FEW_STEPS, "passes": _blocks._FASTEST_PASSES})
        for options in lacking:
            with self.subTest(**options), mock.patch.object(_blocks, "_PASSES", options.get("passes", _blocks._SPAN_PASSES)):
                message = self.refusal(tape_precision="half", **{name: value for name, value in options.items() if name != "passes"})
                self.assertIn("CUDA or ROCm", message)
                needs = KEEPS_HALF_RATES or options["matrix_precision"] == "single"
                self.assertEqual(("half-precision products" in message, "at least 64 steps" in message), (needs, needs))

    def test_a_network_learns_on_after_half_rates_were_refused(self) -> None:
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        with self.assertRaises(ValueError):
            model.train_blocks(inputs_of(), targets_of(), block=STEPS, eta=.02, tape_precision="half", **INTEGRATION)
        model.train_blocks(inputs_of(), targets_of(), block=STEPS, eta=.02, **INTEGRATION)

    @unittest.skipIf(KEEPS_HALF_RATES, f"{BLOCK_DEVICE} keeps a span's rates as halves")
    def test_a_backend_that_keeps_its_rates_in_single_precision_refuses_half_rates(self) -> None:
        message = self.refusal(matrix_precision="half", tape_precision="half")
        self.assertIn("CUDA or ROCm", message)
        self.assertNotIn("steps", message)


if __name__ == "__main__":
    unittest.main()

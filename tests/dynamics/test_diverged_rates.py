"""A neuron whose potential is not a number has a rate that is none, in whichever place of a kernel it lies."""

from __future__ import annotations

import unittest
from array import array
from collections.abc import Callable
from math import inf, isnan, nan
from typing import TYPE_CHECKING, Any
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT

from elisa_learn import DenseGLE, MultilayerGLE, RowTrainer, SignalTrainer
from elisa_learn._gpu_training import _blocks
from elisa_learn.objectives import NormalLikelihood, SquaredError

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

# Wide enough for every kernel's widest group of neurons, and for some that are left over.
NEURONS, BATCH = 19, 2
TIMING: Dynamics = {"dt": 1.0, "tau_m": 1.0, "tau_r": 1.0}
# What each activation makes of a potential of minus and of plus infinity.
BOUNDS = {"linear": (-inf, inf), "tanh": (-1.0, 1.0), "logistic": (0.0, 1.0), "relu": (0.0, inf), "leaky_relu": (-inf, inf),
          "elu": (-1.0, inf), "softplus": (0.0, inf)}
PASSES = {"a layer at a time": _blocks._LAYER_PASSES, "wavefronts": _blocks._WAVEFRONT_PASSES,
          "spans": _blocks._SPAN_PASSES}
INPUTS = [[[0.5], [-0.25]]]


def network(activation: str, potentials: dict[int, float], device: str = "cpu", *, onward: bool = False) -> MultilayerGLE:
    """One layer whose neurons have the given potentials beside ordinary ones, and one more behind it where `onward`."""
    bias = [potentials.get(neuron, 0.3 * neuron - 2.5) for neuron in range(NEURONS)]
    layers = [DenseGLE(BATCH, 1, NEURONS, [0.1] * NEURONS, bias=bias, activation=activation)]
    if onward:
        layers.append(DenseGLE(BATCH, NEURONS, 1, [0.1] * NEURONS))
    return MultilayerGLE(layers, device=device)


def stepped(model: MultilayerGLE, eta: float) -> list[list[float]]:
    silence = [[[0.0] * NEURONS] * BATCH]
    recorded = model.run(INPUTS, silence, eta=eta, record_layer=0, **TIMING)
    return recorded.tolist()[0]  # type: ignore[return-value]  # nested by its shape


def in_blocks(passes: int) -> Callable[[MultilayerGLE], Any]:
    def rates(model: MultilayerGLE) -> list[list[float]]:
        with mock.patch.object(_blocks, "_PASSES", passes):
            rates = model.run_blocks(INPUTS, block=1, record_layer=0, **TIMING)
            return rates.tolist()[0]  # type: ignore[return-value]  # nested by its shape

    return rates


def rows(model: MultilayerGLE) -> list[list[float]]:
    flat = [value for row in INPUTS[0] for value in row]
    found = list(RowTrainer(model).rows(array("f", flat)))
    return [found[first:first + NEURONS] for first in range(0, len(found), NEURONS)]


ON_THE_PROCESSOR: dict[str, Callable[[MultilayerGLE], Any]] = {
    "steps": lambda model: stepped(model, 0.0),
    "steps that learn": lambda model: stepped(model, 1e-3),
    "signals": lambda model: SignalTrainer(model, **TIMING).forward(INPUTS).tolist()[0],
    "rows": rows,
}
ON_A_DEVICE: dict[str, Callable[[MultilayerGLE], Any]] = {
    "steps": lambda model: stepped(model, 0.0),
    "steps that learn": lambda model: stepped(model, 1e-3),
    **{name: in_blocks(passes) for name, passes in PASSES.items()},
}


class DivergedRates(unittest.TestCase):
    def assert_every_place_shows(self, device: str, ways: dict[str, Callable[[MultilayerGLE], Any]]) -> None:
        for activation, (lowest, highest) in BOUNDS.items():
            for name, rates in ways.items():
                usual = rates(network(activation, {}, device))
                for place in range(NEURONS):
                    # The place beside it is at a bound, so that a mix-up of the two would show as well.
                    beside, bound = (place + 1) % NEURONS, (-inf, inf)[place % 2]
                    with self.subTest(device=device, activation=activation, way=name, place=place):
                        found = rates(network(activation, {place: nan, beside: bound}, device))
                        for sample, row in enumerate(found):
                            self.assertTrue(isnan(row[place]), row[place])
                            self.assertAlmostEqual(row[beside], (lowest, highest)[place % 2], places=6)
                            for neuron in {*range(NEURONS)} - {place, beside}:
                                self.assertEqual(row[neuron], usual[sample][neuron])

    def test_the_processor_shows_it_in_every_place(self) -> None:
        self.assert_every_place_shows("cpu", ON_THE_PROCESSOR)

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_a_device_shows_it_in_every_place(self) -> None:
        self.assert_every_place_shows(BLOCK_DEVICE, ON_A_DEVICE)

    def test_a_loss_shows_what_became_of_a_hidden_layer(self) -> None:
        targets = [[[0.0], [0.0]]]
        for device in ("cpu", BLOCK_DEVICE) if BLOCKS_BUILT else ("cpu",):
            for activation in BOUNDS:
                with self.subTest(device=device, activation=activation):
                    model = network(activation, {NEURONS // 2: nan}, device, onward=True)
                    self.assertTrue(isnan(model.train(INPUTS, targets, eta=1e-3, **TIMING)))
                    if device != "cpu":
                        self.assertTrue(isnan(model.train_blocks(INPUTS, targets, eta=1e-3, block=1, **TIMING)))

    def test_an_objective_refuses_it_in_every_place(self) -> None:
        # Eleven values, for the likelihood spreads behind their means: some are taken at once, the last ones one by one.
        for objective, first in ((SquaredError(), 0), (NormalLikelihood(), 11)):
            for place in range(11):
                rates = array("f", [0.1] * (first + 11))
                rates[first + place] = nan
                with self.subTest(objective=type(objective).__name__, place=place):
                    answers = memoryview(rates).cast("B").cast("f", (1, len(rates)))
                    with self.assertRaisesRegex(ValueError, "not a number"):
                        objective.add(answers, array("f", rates), targets=array("f", [0.2] * 11))


if __name__ == "__main__":
    unittest.main()

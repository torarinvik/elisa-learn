"""Each layer can scale the network's learning rate, and a scale of zero freezes it."""

from __future__ import annotations

import os
from random import Random
from typing import TYPE_CHECKING
import unittest

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Device, Dynamics


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
SETTINGS: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
BATCH, WIDTHS, STEPS = 3, (4, 6, 2), 6


def frames(seed: int, width: int) -> list[list[list[float]]]:
    random = Random(seed)
    return [[[random.uniform(-1, 1) for _ in range(width)] for _ in range(BATCH)] for _ in range(STEPS)]


def network(scales: tuple[float, float] = (1., 1.), device: Device = DEVICE) -> MultilayerGLE:
    return MultilayerGLE([DenseGLE.initialized(BATCH, inputs, outputs, activation="tanh", seed=position,
                                               eta_scale=scale)
                          for position, (inputs, outputs, scale) in enumerate(zip(WIDTHS, WIDTHS[1:], scales))],
                         device=device)


class EtaScaleTests(unittest.TestCase):
    def test_a_frozen_layer_keeps_its_weights_while_the_others_learn(self) -> None:
        trained = network((0., 1.))
        before = trained.state_dict()["layers"]
        trained.train(frames(1, WIDTHS[0]), frames(2, WIDTHS[-1]), eta=.1, weight_decay=.2, **SETTINGS)
        after = trained.state_dict()["layers"]
        self.assertEqual((after[0]["weights"], after[0]["bias"]), (before[0]["weights"], before[0]["bias"]))
        self.assertNotEqual(after[1]["weights"], before[1]["weights"])

    def test_halving_a_layers_scale_halves_its_rate(self) -> None:
        def single(scale: float) -> MultilayerGLE:
            return MultilayerGLE([DenseGLE.initialized(BATCH, 4, 2, seed=3, eta_scale=scale)], device=DEVICE)

        halved, slower = single(.5), single(1.)
        inputs, targets = frames(3, 4), frames(4, 2)
        self.assertEqual(halved.train(inputs, targets, eta=.1, **SETTINGS),
                         slower.train(inputs, targets, eta=.05, **SETTINGS))
        self.assertEqual(halved.state_dict()["layers"][0]["weights"], slower.state_dict()["layers"][0]["weights"])

    def test_a_scale_of_one_changes_nothing_and_checkpoints_keep_the_others(self) -> None:
        self.assertNotIn("eta_scale", network().state_dict()["layers"][0])
        scaled = network((.25, 1.))
        checkpoint = scaled.state_dict()
        self.assertEqual(checkpoint["layers"][0]["eta_scale"], .25)
        self.assertEqual(MultilayerGLE.from_state_dict(checkpoint, device=DEVICE).state_dict(), checkpoint)
        with self.assertRaises(ValueError):
            DenseGLE.initialized(BATCH, 4, 2, eta_scale=-1.)

    def test_set_eta_scale_unfreezes_a_layer_for_later_chunks(self) -> None:
        trained, reference = network((0., 1.)), network((1., 1.))
        trained.set_eta_scale(0, 1.)
        inputs, targets = frames(5, WIDTHS[0]), frames(6, WIDTHS[-1])
        self.assertEqual(trained.train(inputs, targets, eta=.1, **SETTINGS),
                         reference.train(inputs, targets, eta=.1, **SETTINGS))
        reference_layers = reference.state_dict()["layers"]
        trained_layers = trained.state_dict()["layers"]
        self.assertEqual([layer["weights"] for layer in trained_layers],
                         [layer["weights"] for layer in reference_layers])
        trained.set_eta_scale(-1, 0.)
        frozen = trained.state_dict()["layers"][-1]["weights"]
        trained.train(inputs, targets, eta=.1, **SETTINGS)
        self.assertEqual(trained.state_dict()["layers"][-1]["weights"], frozen)

    def test_population_networks_keep_their_layers_scales(self) -> None:
        if DEVICE != "cpu":
            # The networks on a GPU share one layout, so they must share their scales.
            with self.assertRaises(ValueError):
                GLEPopulation([network((0., 1.), "cpu"), network((1., 1.), "cpu")], device=DEVICE)
        population = GLEPopulation([network((0., 1.), "cpu") for _ in range(2)], device=DEVICE)
        before = population.state_dicts()
        population.train([frames(7, WIDTHS[0])] * 2, [frames(8, WIDTHS[-1])] * 2, eta=.1, **SETTINGS)
        for old, new in zip(before, population.state_dicts()):
            self.assertEqual(old["layers"][0]["weights"], new["layers"][0]["weights"])
            self.assertNotEqual(old["layers"][1]["weights"], new["layers"][1]["weights"])


if __name__ == "__main__":
    unittest.main()

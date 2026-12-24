"""A CPU network that the processor's trainer takes, and the network that `BlockLearner` trains on the CPU."""

from __future__ import annotations

import unittest
from array import array
from random import Random
from typing import TYPE_CHECKING

from elisa_learn import MultilayerGLE
from elisa_learn._arguments import _weight_keep
from elisa_learn._gpu_training._trainer import BlockPlan
from elisa_learn._gpu_training._processor import ProcessorTraining
from elisa_learn.networks import BlockLearner, DenseNetwork

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics, Losses

BATCH, WIDTHS, ACTIVATIONS, STEPS, ETA = 3, (5, 7, 3), ("tanh", "logistic"), 12, 0.02
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}
# Tape, reverse, fit the gains, sum the gradient and step.
PHASES = 1 | 2 | 4 | 16 | 32


def frames(seed: int, width: int) -> array[float]:
    draw = Random(seed)
    return array("f", (draw.uniform(-1, 1) for _ in range(STEPS * BATCH * width)))


class ProcessorTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = MultilayerGLE.from_widths(BATCH, WIDTHS, activation=ACTIVATIONS[0], output_activation=ACTIVATIONS[1],
                                               seed=2)
        self.inputs, self.targets = frames(1, WIDTHS[0]), frames(2, WIDTHS[-1])

    def trained(self, trainer: ProcessorTraining, continues: bool, record_layer: int = len(WIDTHS)) -> Losses:
        plan = BlockPlan(length=6, phases=PHASES, boundary=1, continues=continues, feeds_back=1, supervised=1,
                         record_layer=record_layer, forgetting=0.99, cut=0.1)
        return trainer.run_blocks(self.inputs, self.targets, BATCH, STEPS, (*TIMING.values(), ETA, _weight_keep(ETA, 0.0)),
                                  plan)

    def test_the_layers_end_in_the_bits_of_a_whole_training(self) -> None:
        network = DenseNetwork(BATCH, WIDTHS, ACTIVATIONS, seed=2)
        learner = BlockLearner(network, block=6, boundary="calibrated")
        expected = learner.train(self.inputs, self.targets, rates=[ETA] * 3, **TIMING).losses
        trainer = ProcessorTraining(self.model, threads=2)
        for number, loss in enumerate(expected):
            trainer.load(self.model)
            self.assertAlmostEqual(self.trained(trainer, number > 0), loss, places=6)
            trainer.store(self.model)
        for place, layer in enumerate(self.model.layers):
            self.assertEqual((list(layer.weights), list(layer.bias)),
                             (list(network.part(place, "weights")), list(network.part(place, "bias"))))

    def test_a_network_with_new_moments_needs_another_trainer(self) -> None:
        trainer = ProcessorTraining(self.model)
        self.assertTrue(trainer.fits(self.model))
        self.model._start_moments(("velocity",))
        self.assertFalse(trainer.fits(self.model))

    def test_what_the_processor_lacks_is_refused_and_ends_the_trainer(self) -> None:
        trainer = ProcessorTraining(self.model)
        with self.assertRaisesRegex(RuntimeError, "record no rates"):
            self.trained(trainer, False, record_layer=0)
        with self.assertRaisesRegex(RuntimeError, "restore a checkpoint"):
            self.trained(trainer, False)


if __name__ == "__main__":
    unittest.main()

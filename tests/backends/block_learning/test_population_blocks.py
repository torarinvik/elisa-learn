"""Block learning for a population on a GPU: every network learns as it would alone."""

from __future__ import annotations

from array import array
from math import sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import GLEPopulation, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Checkpoint, Dynamics

NETWORKS, BATCH, WIDTHS, STEPS = 3, 3, (2, 7, 3), 12
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}


def inputs_of(network: int) -> list[list[list[float]]]:
    """Network `network`'s own input sequence."""
    return [[[sin(.7 * step + sample + feature + network) for feature in range(WIDTHS[0])] for sample in range(BATCH)]
            for step in range(STEPS)]


def targets_of(network: int) -> list[list[list[float]]]:
    """Network `network`'s own target sequence."""
    return [[[.5 * sin(.3 * step + 2 * sample + output - network) for output in range(WIDTHS[-1])]
             for sample in range(BATCH)] for step in range(STEPS)]


def members(**options: Any) -> list[MultilayerGLE]:
    """Each network of the population, on the CPU, from its own seed."""
    return [MultilayerGLE.from_widths(BATCH, WIDTHS, seed=seed, **options) for seed in range(NETWORKS)]


def packed(sequences: list[list[list[list[float]]]], width: int) -> memoryview[float]:
    """Every network's sequence as one (networks, steps, batch, width) FP32 buffer."""
    values = array("f", [value for sequence in sequences for frame in sequence for row in frame for value in row])
    return memoryview(values).cast("B").cast("f", [NETWORKS, STEPS, BATCH, width])


def parameters(checkpoint: Checkpoint) -> list[float]:
    """Every weight and bias of one network's checkpoint, in order."""
    return [value for layer in checkpoint["layers"] for name in ("weights", "bias") for value in layer[name]]


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class PopulationBlocks(unittest.TestCase):
    def test_each_network_learns_in_blocks_as_it_would_alone(self) -> None:
        settings = [dict(block=5, optimizer="adam"),
                    dict(block=4, boundary="zero", optimizer="sgd", momentum=.5, whiten=1.0, whiten_cut=.2,
                         whiten_band=.2)]
        setting: dict[str, Any]
        for setting in settings:
            with self.subTest(**setting):
                population = GLEPopulation(members(), device=BLOCK_DEVICE)
                alone = [MultilayerGLE.from_state_dict(member.state_dict(), device=BLOCK_DEVICE)
                         for member in members()]
                for _ in range(3):
                    together = population.train_blocks([inputs_of(n) for n in range(NETWORKS)],
                                                       [targets_of(n) for n in range(NETWORKS)], eta=.05,
                                                       **setting, **INTEGRATION)
                    separate = [model.train_blocks(inputs_of(n), targets_of(n), eta=.05, **setting, **INTEGRATION)
                                for n, model in enumerate(alone)]
                    self.assertEqual(len(together), NETWORKS)
                    for one, other in zip(together, separate):
                        self.assertAlmostEqual(one, other, places=6)
                for checkpoint, model in zip(population.state_dicts(), alone):
                    for one, other in zip(parameters(checkpoint), parameters(model.state_dict())):
                        self.assertAlmostEqual(one, other, places=6)

    def test_a_population_predicts_in_blocks_as_step_by_step(self) -> None:
        """Predicting leaves the weights still, so Metal runs it forward in blocks, and the other backends do when
        told to; the rates match a step by step run."""
        population = GLEPopulation(members(output_activation="softmax"), device=BLOCK_DEVICE)
        backend, results = type(population._gpu), []
        for in_blocks in (False, True):
            with (mock.patch.object(backend, "_FORWARDS_IN_BLOCKS", (BLOCK_DEVICE,) if in_blocks else ()),
                  mock.patch.object(backend, "_run_forward", autospec=True,
                                    side_effect=backend._run_forward) as forward):
                rates = population.predict([inputs_of(n) for n in range(NETWORKS)], from_rest=True, **INTEGRATION)
            self.assertEqual(forward.called, in_blocks)
            results.append([list(view.cast("B").cast("f")) for view in rates])
        for one, other in zip(*results):
            self.assertLess(max(abs(a - b) for a, b in zip(one, other)), 1e-5)

    def test_each_network_takes_gauss_newton_steps_as_it_would_alone(self) -> None:
        """Each network probes with its own noise, keeps its own curvature, and the trust region judges it alone,
        whether the population's sequences come as lists or as one packed buffer."""
        trusting = dict(block=4, eta=1.0, optimizer="gauss_newton", trust=True, damping=1.0, step_bound=.5,
                        probe_seed=3)
        for setting in (trusting, dict(block=4, eta=1.0, optimizer="gauss_newton", step_bound=.5, probe_seed=3)):
            with self.subTest(trust=setting.get("trust", False)):
                self.assert_networks_step_as_alone(setting)

    def assert_networks_step_as_alone(self, setting: dict[str, Any]) -> None:
        population = GLEPopulation(members(), device=BLOCK_DEVICE)
        from_buffers = GLEPopulation(members(), device=BLOCK_DEVICE)
        alone = [MultilayerGLE.from_state_dict(member.state_dict(), device=BLOCK_DEVICE) for member in members()]
        inputs, targets = [inputs_of(n) for n in range(NETWORKS)], [targets_of(n) for n in range(NETWORKS)]
        for _ in range(3):
            together = population.train_blocks(inputs, targets, **setting, **INTEGRATION)
            buffered = from_buffers.train_blocks(packed(inputs, WIDTHS[0]), packed(targets, WIDTHS[-1]), **setting,
                                                 **INTEGRATION)
            separate = [model.train_blocks(inputs_of(n), targets_of(n), **setting, **INTEGRATION)
                        for n, model in enumerate(alone)]
            self.assertEqual(together, buffered)
            for one, other in zip(together, separate):
                self.assertAlmostEqual(one, other, places=6)
        for checkpoint, model in zip(population.state_dicts(), alone):
            for one, other in zip(parameters(checkpoint), parameters(model.state_dict())):
                self.assertAlmostEqual(one, other, places=5)
        learners = [model._block_learner for model in alone]
        self.assertEqual(population._block_learner.accepted, sum(learner.accepted for learner in learners))
        self.assertEqual(population._block_learner.rejected, sum(learner.rejected for learner in learners))

if __name__ == "__main__":
    unittest.main()

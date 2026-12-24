"""The empirical Fisher: the curvature from the outer products of the block's own training gradient, folded where the
Gauss-Newton matrix folds a probe's gradient."""

from __future__ import annotations

import importlib.util
from math import sin
from typing import TYPE_CHECKING, Any
import unittest

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, DEVICE_FLOOR, NOT_BUILT, PROCESSOR_FLOOR
from elisa_learn import MultilayerGLE

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy

    from elisa_learn import BlockPause
    from elisa_learn._types import Dynamics

BATCH, WIDTHS, STEPS = 3, (2, 7, 3), 12
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
INPUTS = [[[sin(.7 * step + sample + feature) for feature in range(WIDTHS[0])] for sample in range(BATCH)]
          for step in range(STEPS)]
TARGETS = [[[.5 * sin(.3 * step + 2 * sample + output) for output in range(WIDTHS[-1])] for sample in range(BATCH)]
           for step in range(STEPS)]
FISHER: dict[str, Any] = dict(optimizer="empirical_fisher", eta=1.0, boundary="zero", trust=False)
# How far a factor, divided by its trace, may lie from the gradient's outer product divided by its own: the device
# folds in single precision, and the plain step that gives the gradient here rounds each parameter it moves.
RELATIVE = 1e-3


def network() -> MultilayerGLE:
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)


def parameters(model: MultilayerGLE) -> list[float]:
    """Every weight and bias of the network, in order."""
    return [value for layer in model.state_dict()["layers"] for name in ("weights", "bias") for value in layer[name]]


def layer_gradients() -> list[numpy.ndarray]:
    """Each layer's gradient over one block of every step, as its neurons by its inputs and one, the bias last: what
    a plain step moves the parameters by, up to its rate and sign."""
    import numpy
    model = network()
    before = model.state_dict()["layers"]
    model.reset_state()
    model.train_blocks(INPUTS, TARGETS, block=STEPS, eta=1.0, boundary="zero", **INTEGRATION)
    after = model.state_dict()["layers"]
    return [numpy.concatenate([numpy.subtract(old["weights"], new["weights"]).reshape(outputs, inputs),
                               numpy.subtract(old["bias"], new["bias"])[:, None]], axis=1)
            for old, new, inputs, outputs in zip(before, after, WIDTHS, WIDTHS[1:])]


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
@unittest.skipIf(importlib.util.find_spec("numpy") is None, "NumPy supplies the comparison")
class EmpiricalFisher(unittest.TestCase):
    def assert_proportional(self, factor: memoryview[float], product: numpy.ndarray, message: str) -> None:
        import numpy
        scaled, expected = factor / numpy.trace(factor), product / numpy.trace(product)
        self.assertLess(numpy.max(numpy.abs(scaled - expected)), RELATIVE * numpy.max(numpy.abs(expected)), message)

    def test_the_factors_are_the_outer_products_of_the_blocks_own_gradient(self) -> None:
        """After one block, each layer's factors are its gradient's products with itself, up to their scale, whether
        the host folds them or the device does."""
        gradients = layer_gradients()
        for on_device in (False, True):
            with self.subTest(on_device=on_device):
                model = network()
                model.reset_state()
                model.train_blocks(INPUTS, TARGETS, block=STEPS, probe_every=1,
                                   damping_floor=DEVICE_FLOOR if on_device else PROCESSOR_FLOOR, **FISHER, **INTEGRATION)
                curvature = model._block_learner.curvature
                for layer, gradient in enumerate(gradients):
                    self.assert_proportional(curvature.left[layer], gradient @ gradient.T, f"layer {layer}, left")
                    self.assert_proportional(curvature.right[layer], gradient.T @ gradient, f"layer {layer}, right")

    def test_no_probe_runs_so_the_probe_seed_changes_nothing(self) -> None:
        """The Gauss-Newton matrix's probes draw their noise from the seed; the empirical Fisher draws none."""
        def trained(**options: int | str) -> list[float]:
            model = network()
            for _ in range(3):
                model.reset_state()
                model.train_blocks(INPUTS, TARGETS, block=4, probe_every=1, **{**FISHER, **options}, **INTEGRATION)
            return parameters(model)
        self.assertEqual(trained(probe_seed=0), trained(probe_seed=5))
        newton: dict[str, Any] = dict(optimizer="gauss_newton")
        self.assertNotEqual(trained(probe_seed=0, **newton), trained(probe_seed=5, **newton))

    def test_it_folds_the_gradient_as_the_pause_after_the_gradient_left_it(self) -> None:
        """Processes that each train on part of a batch add their gradients at that pause, so the factors are the
        products of what the pause left: a gradient doubled there makes factors four times as large."""
        import numpy

        def factors(before_step: Callable[..., Any] | None = None) -> list[numpy.ndarray]:
            model = network()
            model.reset_state()
            model.train_blocks(INPUTS, TARGETS, block=STEPS, probe_every=1, before_step=before_step, **FISHER,
                               **INTEGRATION)
            curvature = model._block_learner.curvature
            return [numpy.array(factor) for factor in (*curvature.left, *curvature.right)]

        def doubled(pause: BlockPause) -> None:
            if pause.kind == "gradient":
                pause.set_gradient([2.0 * value for value in pause.gradient()])

        for plain, scaled in zip(factors(), factors(doubled)):
            self.assertLess(numpy.max(numpy.abs(scaled - 4 * plain)), RELATIVE * numpy.max(numpy.abs(4 * plain)))

    def test_its_steps_lower_the_loss(self) -> None:
        """With and without the trust region, each layer's step bounded so that forty blocks can move it far enough."""
        bounded = dict(step_bound=.05, probe_every=1)
        options: dict[str, Any]
        for options in (bounded, dict(bounded, trust=True, damping=1.0)):
            with self.subTest(**options):
                model, losses = network(), []
                for _ in range(40):
                    model.reset_state()
                    losses.append(model.train_blocks(INPUTS, TARGETS, block=STEPS, **{**FISHER, **options},
                                                     **INTEGRATION))
                self.assertLess(losses[-1], .7 * losses[0])

    def test_it_checks_the_settings_it_shares_with_the_gauss_newton_matrix(self) -> None:
        wrong: dict[str, Any]
        for wrong in (dict(probe_every=0), dict(invert_every=0), dict(damping_floor=-.1), dict(step_bound=0.0),
                      dict(curvature_block=-1)):
            with self.subTest(**wrong), self.assertRaises(ValueError):
                network().train_blocks(INPUTS, TARGETS, block=4, **{**FISHER, **wrong}, **INTEGRATION)


if __name__ == "__main__":
    unittest.main()

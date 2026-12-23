"""Curvature steps that the library takes in one call on a GPU, against the same ones a device call at a time."""

from __future__ import annotations

import unittest
from array import array
from typing import Any
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from backends.block_learning.test_population_blocks import (
    BATCH,
    INTEGRATION,
    NETWORKS,
    WIDTHS,
    inputs_of,
    members,
    targets_of,
)
from elisa_learn import GLEPopulation, MultilayerGLE
from elisa_learn._gpu_training import _blocks, _curvature

CALLS = 3


def trained(whole: bool, count: int, damping: float | None = None, native: bool | None = None,
            **options: Any) -> tuple[list[Any], bytes, tuple[Any, ...], list[float], list[Any]]:
    """What `CALLS` calls leave of `count` networks: the losses, the device's state, where their learner is, and
    how much the device raised the factors it inverted last, or the factors themselves where the processor keeps them.
    A pause that does nothing has Python take the blocks unless `whole`. Checks that the library took them then, or as
    `native` says."""
    model = (GLEPopulation(members()[:count], device=BLOCK_DEVICE) if count > 1
             else MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE))
    lessons = [[of(network) for network in range(count)] if count > 1 else of(0) for of in (inputs_of, targets_of)]
    pause: dict[str, Any]
    pause, losses = {} if whole else {"before_step": lambda pause: None}, []
    learner = model._block_learner
    with mock.patch.object(_blocks, "follow", wraps=_blocks.follow) as calls:
        for call in range(CALLS):
            losses.append(model.train_blocks(*lessons, eta=.5, block=5, **options, **pause, **INTEGRATION))
            if damping is not None and call == 0:
                learner.curvatures[0].damping = damping
    there = isinstance(learner._preconditioner, _curvature.DevicePreconditioner)
    if not there and options.get("damping_floor", 1.0) >= _curvature.DEVICE_DAMPING_FLOOR:
        raise unittest.SkipTest(f"the {BLOCK_DEVICE} device does not keep the curvature")
    if calls.call_count != (CALLS if (whole if native is None else native) else 0):
        raise AssertionError(f"the library took {calls.call_count} of {CALLS} calls")
    counts = (learner.newton_counts, learner.accepted, learner.rejected, learner.continues)
    dampings = [each.damping for each in learner.curvatures]
    kept = (learner._preconditioner.covers(model._gpu) if there
            else [each.factors.tobytes() for each in learner.curvatures])
    return losses, model._gpu.raw_state().tobytes(), counts, dampings, kept


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class LiveBlocks(unittest.TestCase):
    def test_a_call_ends_in_the_same_bits_as_its_blocks_one_by_one(self) -> None:
        choices = ({}, {"trust": False}, {"boundary": "calibrated", "whiten": .5, "whiten_band": .2},
                   {"probe_every": 1, "invert_every": 2, "weight_decay": .1},
                   {"curvature_block": 2, "step_bound": None}, {"optimizer": "empirical_fisher", "probe_seed": -3})
        for count in (1, NETWORKS):
            for options in choices:
                with self.subTest(networks=count, **options):
                    options: dict[str, Any] = {"optimizer": "gauss_newton", "trust": True, **options}
                    self.assertEqual(trained(True, count, **options), trained(False, count, **options))

    def test_the_processor_keeps_the_curvature_that_a_device_cannot(self) -> None:
        """Under a damping floor of a thousandth the factors need double precision, in one call as in several."""
        choices = ({}, {"trust": False, "boundary": "calibrated"}, {"probe_every": 1, "invert_every": 2, "curvature_block": 2},
                   {"optimizer": "empirical_fisher", "step_bound": None, "damping": .1})
        for count in (1, NETWORKS):
            for options in choices:
                with self.subTest(networks=count, **options):
                    options: dict[str, Any] = {
                        "optimizer": "gauss_newton", "trust": True, "damping_floor": 0.0, "damping": 1e-4, **options
                    }
                    ended = trained(True, count, **options)
                    self.assertEqual(ended, trained(False, count, **options))
                    self.assertTrue(all(any(factors) for factors in ended[-1]))

    def test_a_damping_that_moves_and_comes_back_leaves_the_inverses_stale(self) -> None:
        """Where the trust region refuses a step and keeps the next two, a call ends at the damping it began with, but
        with the inverses of another. No probe follows that would have them taken anew."""
        def ended(**pause: Any) -> tuple[list[float], bytes, tuple[int, int]]:
            model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=1, device=BLOCK_DEVICE)
            learner, dampings = model._block_learner, []
            for first in (0, 3, 6, 9) * 3:
                lessons = (of(0)[first:first + 3] for of in (inputs_of, targets_of))
                model.train_blocks(*lessons, block=1, eta=.1, optimizer="gauss_newton", trust=True, step_bound=None,
                                   damping=1.0, damping_floor=1.0, probe_every=64, **pause, **INTEGRATION)
                dampings.append(learner.curvatures[0].damping)
            return dampings, model._gpu.raw_state().tobytes(), (learner.accepted, learner.rejected)

        self.assertEqual(ended(), ended(before_step=lambda pause: None))

    def test_settings_the_library_does_not_hold_stay_with_python(self) -> None:
        for options in ({"probe_every": 2**32 + 1}, {"curvature_decay": -.5}):
            with self.subTest(**options):
                options: dict[str, Any] = {"optimizer": "gauss_newton", "trust": True, **options}
                self.assertEqual(trained(True, 1, native=False, **options), trained(False, 1, **options))

    def test_the_processor_inverts_what_the_device_refuses(self) -> None:
        """A damping below zero leaves no damped factor positive definite, so the device refuses the inversion."""
        for count in (1, NETWORKS):
            with self.subTest(networks=count):
                options: dict[str, Any] = {
                    "optimizer": "gauss_newton", "trust": False, "probe_every": 1, "damping": -1.0
                }
                ended = trained(True, count, **options)
                self.assertEqual(ended, trained(False, count, **options))
                self.assertGreater(ended[-1][0], 0.0)

    def test_every_network_is_tried_where_one_has_no_inverse(self) -> None:
        """The first network's factors are zero, so nothing inverts them, and the device refuses the last one's. The
        device notes how far it raised each network's factors, which the next call starts from."""
        def tried(**pause: object) -> tuple[list[float], tuple[int, int]]:
            population = GLEPopulation(members(), device=BLOCK_DEVICE)
            lessons = [[of(network) for network in range(NETWORKS)] for of in (inputs_of, targets_of)]
            options: dict[str, Any] = {
                "block": 5, "eta": .5, "optimizer": "gauss_newton", "probe_every": 64, **pause, **INTEGRATION
            }
            population.train_blocks(*lessons, **options)
            learner, steps = population._block_learner, population._block_learner._preconditioner
            population._gpu.write_curvature(array("f", bytes(4 * steps._factors)), 0)
            learner.curvatures[-1]._damped(-1.0)
            with self.assertRaisesRegex(ArithmeticError, "Cannot invert the damped curvature"):
                population.train_blocks(*lessons, **options)
            return steps.covers(population._gpu), learner.newton_counts

        whole = tried()
        self.assertGreater(whole[0][-1], 0.0)
        self.assertEqual(whole, tried(before_step=lambda pause: None))


if __name__ == "__main__":
    unittest.main()

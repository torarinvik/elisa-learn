"""Curvature steps that the library takes in one call on a GPU, against the same ones a device call at a time."""
import unittest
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


def trained(whole, count, damping=None, **options):
    """What `CALLS` calls leave of `count` networks: the losses, the device's state, where their learner is, and
    how much the device raised the factors it inverted last. A pause that does nothing has Python take the blocks
    unless `whole`."""
    model = (GLEPopulation(members()[:count], device=BLOCK_DEVICE) if count > 1
             else MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE))
    lessons = [[of(network) for network in range(count)] if count > 1 else of(0) for of in (inputs_of, targets_of)]
    pause, losses = {} if whole else {"before_step": lambda pause: None}, []
    learner = model._block_learner
    with mock.patch.object(_blocks, "follow", wraps=_blocks.follow) as calls:
        for call in range(CALLS):
            losses.append(model.train_blocks(*lessons, eta=.5, block=5, **options, **pause, **INTEGRATION))
            if damping is not None and call == 0:
                learner.curvatures[0].damping = damping
    if not isinstance(learner._preconditioner, _curvature.DevicePreconditioner):
        raise unittest.SkipTest(f"the {BLOCK_DEVICE} device does not keep the curvature")
    if calls.call_count != (CALLS if whole else 0):
        raise AssertionError(f"the library took {calls.call_count} of {CALLS} calls")
    counts = (learner.newton_counts, learner.accepted, learner.rejected, learner.continues)
    dampings, covers = [each.damping for each in learner.curvatures], learner._preconditioner.covers(model._gpu)
    return losses, model._gpu.raw_state().tobytes(), counts, dampings, covers


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class LiveBlocks(unittest.TestCase):
    def test_a_call_ends_in_the_same_bits_as_its_blocks_one_by_one(self):
        choices = ({}, {"trust": False}, {"boundary": "calibrated", "whiten": .5, "whiten_band": .2},
                   {"probe_every": 1, "invert_every": 2, "weight_decay": .1},
                   {"curvature_block": 2, "step_bound": None}, {"optimizer": "empirical_fisher", "probe_seed": -3})
        for count in (1, NETWORKS):
            for options in choices:
                with self.subTest(networks=count, **options):
                    options = {"optimizer": "gauss_newton", "trust": True, **options}
                    self.assertEqual(trained(True, count, **options), trained(False, count, **options))

    def test_the_processor_inverts_what_the_device_refuses(self):
        """A damping below zero leaves no damped factor positive definite, so the device refuses the inversion."""
        for count in (1, NETWORKS):
            with self.subTest(networks=count):
                options = {"optimizer": "gauss_newton", "trust": False, "probe_every": 1, "damping": -1.0}
                ended = trained(True, count, **options)
                self.assertEqual(ended, trained(False, count, **options))
                self.assertGreater(ended[-1][0], 0.0)


if __name__ == "__main__":
    unittest.main()

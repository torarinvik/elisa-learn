"""How the device inverts damped curvature factors its solver refuses: anew, with every diagonal value raised by a
cover that grows eightfold with each refusal, a few times at most, before the host inverts them. A network's next
inversion starts at the cover its last one needed, and one cover lower where the first attempt sufficed."""

from __future__ import annotations

import importlib.util
from math import sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import GLEPopulation, MultilayerGLE
from elisa_learn._gpu_training import _curvature
from elisa_learn._gpu_training._curvature import Curvature

if TYPE_CHECKING:
    import numpy

    from elisa_learn._types import Dynamics

ON_DEVICE = BLOCK_DEVICE in ("cuda", "rocm", "metal") and importlib.util.find_spec("numpy") is not None
BATCH, STEPS = 3, 8
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
# The block that leaves a network's matrices on the device before a test writes its factors over them: damped enough
# that the device takes its own inversion at once.
NEWTON: dict[str, Any] = dict(optimizer="gauss_newton", eta=1.0, probe_every=2, damping=1.0)
# The first cover, NewtonCover::SHARE in newton_layout.elisa, how much larger each retry's is, NewtonCover::GROWTH,
# and how many retries there are at most, NewtonCover::RETRIES.
FIRST_COVER, GROWTH, RETRIES = 2.0 ** -21, 8.0, 4
LAST_COVER = FIRST_COVER * GROWTH ** (RETRIES - 1)
# Hidden layers of 300 and 200 neurons: factors of 300 and 301 rows, which the device's solver inverts, and of 200 and
# 201, which a block of the kernels' threads inverts, beside narrow ones of 3 rows.
WIDTHS = (2, 300, 200, 3)
# A hidden layer of 4,096 neurons: factors of 4,096 and 4,097 rows, as wide as the widest the race trains.
WIDE_WIDTHS = (2, 4096, 3)
# The fewest rows of a factor that is taken as near rank one here; the narrower ones are identities over 256.
NEAR_RANK_ONE_FROM = 200
# A damping too small to lift the factors' eigenvalues by much itself.
TINY_DAMPING = 1e-6
# How far a covered factor's inverse may lie from double precision's, relative to its largest value: a hundredth,
# which an inverse taken with another cover misses by far.
COVERED_RELATIVE = 1e-2
# Networks of the population whose sequences train in one call; the first is damped below zero.
NETWORKS, SEQUENCES, SEQUENCE_STEPS, SEQUENCE_WIDTHS = 2, 2, 30, (2, 7, 5, 3)


def inputs_of(widths: tuple[int, ...], steps: int = STEPS, phase: float = 0.0) -> list[list[list[float]]]:
    return [[[sin(.7 * step + sample + feature + phase) for feature in range(widths[0])] for sample in range(BATCH)]
            for step in range(steps)]


def targets_of(widths: tuple[int, ...], steps: int = STEPS, phase: float = 0.0) -> list[list[list[float]]]:
    return [[[.5 * sin(.3 * step + 2 * sample + output - phase) for output in range(widths[-1])]
             for sample in range(BATCH)] for step in range(steps)]


def shortfall_for(widths: tuple[int, ...]) -> float:
    """The share of the diagonal taken from each factor of ones of at least NEAR_RANK_ONE_FROM rows. Scaled to a unit
    diagonal, such a factor has eigenvalues of minus the shortfall over one less it, and a cover c of a factor of n
    rows lifts them by c times n. This shortfall lies halfway, in ratio, between what the first cover and the second
    lift the factors of these widths by, so the first leaves every such factor refused and the second leaves none."""
    rows = [size for outputs, inputs in zip(widths[1:], widths[:-1]) for size in (outputs, inputs + 1)
            if size >= NEAR_RANK_ONE_FROM]
    return (FIRST_COVER * max(rows) * FIRST_COVER * GROWTH * min(rows)) ** .5


def factors_for(widths: tuple[int, ...]) -> list[numpy.ndarray]:
    """Each layer's two factors, over its neurons and over its inputs with the biases as one more: ones less a share
    of their diagonal where they have NEAR_RANK_ONE_FROM rows or more, as a factor near rank one can come out of its
    single-precision sums, else identities over 256."""
    import numpy
    shortfall = shortfall_for(widths)
    return [numpy.ones((size, size)) - shortfall * numpy.eye(size) if size >= NEAR_RANK_ONE_FROM
            else numpy.eye(size) / 256 for outputs, inputs in zip(widths[1:], widths[:-1])
            for size in (outputs, inputs + 1)]


def expected_inverses(matrices: list[numpy.ndarray], cover: float) -> list[numpy.ndarray]:
    """The inverses of the factors damped by TINY_DAMPING at a correction of one, and raised by `cover`, as the
    device takes them: a factor over a layer's neurons divided by its trace, with the damping over its rows added to
    its diagonal; one over the layer's inputs with the damping times the trace over its rows added."""
    import numpy
    found = []
    for place, matrix in enumerate(matrices):
        size, trace = len(matrix), float(numpy.trace(matrices[place - place % 2]))
        damped = (matrix / trace + numpy.eye(size) * TINY_DAMPING / size if place % 2 == 0
                  else matrix + numpy.eye(size) * TINY_DAMPING * trace / size)
        found.append(numpy.linalg.inv(damped + numpy.diag(numpy.diag(damped)) * cover * size))
    return found


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class DeviceOnlyCurvature(unittest.TestCase):
    def test_refused_device_inversion_without_numpy(self) -> None:
        with mock.patch.dict("sys.modules", {"numpy": None}):
            population, _ = refused_population()
            solver = population._block_learner._preconditioner
            self.assertEqual(solver.covers(population._gpu), [LAST_COVER, 0.0])

    def test_training_and_cover_readback_without_host_matrices(self) -> None:
        with mock.patch.dict("sys.modules", {"numpy": None}):
            model = trained(SEQUENCE_WIDTHS)
            solver = model._block_learner._preconditioner
            self.assertEqual(solver.covers(model._gpu), [0.0])
            solver.refresh(model._gpu)
            self.assertGreater(solver.curvatures[0].left[0][0, 0], 0.0)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
@unittest.skipUnless(ON_DEVICE, "the device's Gauss-Newton inversion needs a GPU host, and NumPy")
class DeviceCover(unittest.TestCase):
    def test_a_factor_near_rank_one_that_the_first_cover_leaves_refused_takes_the_next(self) -> None:
        self.assert_inverted_with_the_second_cover(WIDTHS)

    def test_the_widest_factors_near_rank_one_are_inverted_on_the_device(self) -> None:
        """Factors of 4,096 and 4,097 rows, which the solver decomposes, the ROCm driver in diagonal blocks, and
        which Metal's host decomposes on its CPU."""
        self.assert_inverted_with_the_second_cover(WIDE_WIDTHS)

    def assert_inverted_with_the_second_cover(self, widths: tuple[int, ...]) -> None:
        """Writes `factors_for(widths)` over a network's factors, inverts them on the device, and checks that the
        device took them with the second cover itself: it records that cover, and each inverse is that of its damped
        factor raised by it."""
        import numpy
        model = trained(widths)
        matrices = factors_for(widths)
        factors = numpy.concatenate([matrix.ravel() for matrix in matrices]).astype(numpy.float32)
        model._gpu.write_curvature(factors, 0)
        self.assertTrue(model._gpu.invert_curvature(0, TINY_DAMPING, 1.0, 0))
        self.assertEqual(model._block_learner._preconditioner.covers(model._gpu), [FIRST_COVER * GROWTH])
        inverses, first = numpy.empty_like(factors), 0
        model._gpu.read_curvature(inverses, len(factors))
        written = [matrix.astype(numpy.float32).astype(numpy.float64) for matrix in matrices]
        for expected in expected_inverses(written, FIRST_COVER * GROWTH):
            size = len(expected)
            inverse = inverses[first:first + size * size].reshape(size, size)
            self.assertLess(float(abs(inverse - expected).max()), COVERED_RELATIVE * float(abs(expected).max()),
                            msg=f"{size} rows")
            first += size * size

    def test_each_inversion_starts_at_the_cover_the_last_one_needed_and_falls_back(self) -> None:
        """Factors near rank one need the second cover. Identities over 256 written after them need none, yet the
        next inversion starts at the second cover, where the last one ended; each inversion that its first attempt
        suffices for starts the next one cover lower, until the factors are taken uncovered again."""
        import numpy
        model = trained(WIDTHS)
        near_rank_one = numpy.concatenate([matrix.ravel() for matrix in factors_for(WIDTHS)]).astype(numpy.float32)
        identities = numpy.concatenate([numpy.eye(size).ravel() / 256 for outputs, inputs in
                                        zip(WIDTHS[1:], WIDTHS[:-1]) for size in (outputs, inputs + 1)])
        identities = identities.astype(numpy.float32)
        found = []
        for factors in (near_rank_one, identities, identities, identities):
            model._gpu.write_curvature(factors, 0)
            self.assertTrue(model._gpu.invert_curvature(0, TINY_DAMPING, 1.0, 0))
            found.extend(model._block_learner._preconditioner.covers(model._gpu))
        self.assertEqual(found, [FIRST_COVER * GROWTH, FIRST_COVER * GROWTH, FIRST_COVER, 0.0])

    def test_factors_every_cover_leaves_refused_are_left_to_the_host(self) -> None:
        """A damping below zero leaves no damped factor positive definite, whatever the cover: the device refuses
        them with the last cover it tried."""
        model = trained(SEQUENCE_WIDTHS)
        self.assertFalse(model._gpu.invert_curvature(0, -1.0, 1.0, 0))
        self.assertEqual(model._block_learner._preconditioner.covers(model._gpu), [LAST_COVER])

    def test_a_call_over_sequences_takes_anew_only_the_networks_still_refused(self) -> None:
        """The first network of a population is damped below zero, so the device refuses its factors at every cover
        and the host inverts them; the second's it takes at once, and leaves them so while it retries the first's."""
        population, _ = refused_population()
        self.assertEqual(population._block_learner._preconditioner.covers(population._gpu), [LAST_COVER, 0.0])

    def test_a_call_over_sequences_starts_each_network_at_the_cover_its_last_inversion_needed(self) -> None:
        """Once its damping is positive again, the first network's inversions start at the last cover, where its
        last one ended, and each that succeeds at once starts the next a cover lower: after the two or three that a
        call of two sequences takes, it ends one or two covers under the last. The second network's stay uncovered."""
        population, sequences = refused_population()
        population._block_learner.curvatures[0].damping = 1.0
        population.train_sequences(*sequences, eta=[1.0, .5], optimizer="gauss_newton", probe_every=1, **INTEGRATION)
        covers = population._block_learner._preconditioner.covers(population._gpu)
        self.assertIn(covers[0], (FIRST_COVER * GROWTH ** 2, FIRST_COVER * GROWTH))
        self.assertEqual(covers[1], 0.0)


def refused_population() -> tuple[GLEPopulation, tuple[list[list[Any]], list[list[Any]]]]:
    """A population of NETWORKS networks after one call over SEQUENCES sequences each, the first network damped below
    zero, so that no cover saves its factors; and the sequences, as inputs and targets."""
    made, created = Curvature.__init__, []

    def first_below_zero(curvature: Curvature, *arguments: Any, **keywords: Any) -> None:
        made(curvature, *arguments, **keywords)
        if not created:
            curvature.damping = -1.0
        created.append(curvature)
    members = [MultilayerGLE.from_widths(BATCH, SEQUENCE_WIDTHS, seed=seed) for seed in range(NETWORKS)]
    population = GLEPopulation(members, device=BLOCK_DEVICE)
    inputs = [[inputs_of(SEQUENCE_WIDTHS, SEQUENCE_STEPS, sequence + network) for sequence in range(SEQUENCES)]
              for network in range(NETWORKS)]
    targets = [[targets_of(SEQUENCE_WIDTHS, SEQUENCE_STEPS, sequence + network) for sequence in range(SEQUENCES)]
               for network in range(NETWORKS)]
    with mock.patch.object(Curvature, "__init__", first_below_zero):
        population.train_sequences(inputs, targets, eta=[1.0, .5], optimizer="gauss_newton", probe_every=1,
                                   **INTEGRATION)
    if not isinstance(population._block_learner._preconditioner, _curvature.DevicePreconditioner):
        raise AssertionError(f"the {BLOCK_DEVICE} device left the Gauss-Newton products to the host")
    return population, (inputs, targets)


def trained(widths: tuple[int, ...]) -> MultilayerGLE:
    """A network of `widths` after one block of Gauss-Newton learning, its matrices on the device."""
    model = MultilayerGLE.from_widths(BATCH, widths, seed=0, device=BLOCK_DEVICE)
    model.train_blocks(inputs_of(widths), targets_of(widths), block=STEPS, boundary="zero", **NEWTON, **INTEGRATION)
    if not isinstance(model._block_learner._preconditioner, _curvature.DevicePreconditioner):
        raise AssertionError(f"the {BLOCK_DEVICE} device left the Gauss-Newton products to the host")
    return model


if __name__ == "__main__":
    unittest.main()

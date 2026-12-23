"""The Gauss-Newton step of block learning: the damped Kronecker-factored step, its floor and its bound."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

try:
    import numpy
except ImportError:
    numpy = None

from elisa_learn._gpu_training._blocks import BlockLearner
from elisa_learn._gpu_training._curvature import Curvature, DevicePreconditioner, Preconditioner

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from numpy.typing import NDArray

# Two layers, as (outputs, inputs): each gradient holds a layer's weights, then its biases.
SHAPES = [(3, 2), (2, 3)]
SIZE = sum(outputs * (inputs + 1) for outputs, inputs in SHAPES)


def gradient(seed: int) -> NDArray[Any]:
    return numpy.random.default_rng(seed).standard_normal(SIZE).astype(numpy.float32)


def layer_steps(values: array[float] | NDArray[Any]) -> Iterator[NDArray[Any]]:
    """Each layer's part of a step, as a matrix of outputs by inputs and one: the weights', then the biases'."""
    first, values = 0, numpy.asarray(values, dtype=numpy.float64)
    for outputs, inputs in SHAPES:
        weights = values[first:first + outputs * inputs].reshape(outputs, inputs)
        bias = values[first + outputs * inputs:first + outputs * (inputs + 1)]
        yield numpy.concatenate([weights, bias[:, None]], axis=1)
        first += outputs * (inputs + 1)


def probed(**options: Any) -> Curvature:
    """A curvature that has taken three probes."""
    curvature = Curvature(SHAPES, damping=.5, decay=.9, **options)
    for seed in range(3):
        curvature.probe(gradient(seed))
    return curvature


def kept_blocks(factor: NDArray[Any], block: int) -> NDArray[Any]:
    """The factor with every value outside its diagonal blocks zeroed: rows // block blocks, at least one and at most
    sixteen, each of the rows divided by the count of blocks, the last also the rows left over; zero keeps it whole."""
    rows = len(factor)
    count = min(max(rows // block, 1), 16) if block > 0 else 1
    part = numpy.minimum(numpy.arange(rows) // (rows // count), count - 1)
    return numpy.where(part[:, None] == part[None, :], factor, 0.0)


def kronecker_steps(curvature: Curvature, matrices: Iterable[NDArray[Any]], block: int = 0) -> Iterator[NDArray[Any]]:
    """Each layer's damped Kronecker step for its part of a gradient, each factor read as its diagonal blocks alone."""
    correction = 1 - curvature.decay ** curvature.probes
    for layer, matrix in enumerate(matrices):
        left, right = (numpy.asarray(factors[layer]) / correction for factors in (curvature.left, curvature.right))
        scale = numpy.trace(left)
        left, right = (factor + curvature.damping * scale / len(factor) * numpy.eye(len(factor))
                       for factor in (left, right))
        yield scale * numpy.linalg.inv(kept_blocks(left, block)) @ matrix @ numpy.linalg.inv(kept_blocks(right, block))


class CurvatureSelectionTests(unittest.TestCase):
    def test_the_damping_floor_and_the_device_say_where_the_steps_are_taken(self) -> None:
        for keeps, floor, kind in ((True, .01, DevicePreconditioner), (True, 0., Preconditioner), (False, .01, Preconditioner)):
            model = mock.Mock()
            model._gpu.networks = 1
            model._gpu.keeps_curvature = keeps
            model._gpu.least_damping_floor = .001
            settings = dict(shapes=SHAPES, damping=.5, curvature_decay=.9, damping_floor=floor,
                            step_bound=None, curvature_block=0, invert_every=1)
            with self.subTest(keeps=keeps, floor=floor), mock.patch.dict("sys.modules", {"numpy": None}):
                self.assertIs(type(BlockLearner(model).preconditioner(settings)), kind)


class NativeCurvatureTests(unittest.TestCase):
    def test_pivoting_undoes_multiple_row_exchanges(self) -> None:
        from elisa_learn._cpu import invert_curvature
        values = array("f", [1, 0, 1, 0, 0, 0, 1, 1, 0, 0])
        self.assertTrue(invert_curvature(values, array("I", [1, 3]), 0, 0., 1.))
        self.assertEqual(list(values), [1, 0, 0, 1, 1, 0, 0, 0, 1, 0])

    def test_invalid_layout_or_singular_factor_never_publishes_an_inverse(self) -> None:
        from elisa_learn._cpu import invert_curvature
        for sizes in ([], [2], [0, 2], [2, 3], [2, 1], [2**31, 1]):
            values = array("f", [1, 0, 0, 1] * 2)
            self.assertFalse(invert_curvature(values, array("I", sizes), 0, .1, .5))
            self.assertEqual(list(values), [1, 0, 0, 1] * 2)
        gpu = mock.Mock()
        gpu.invert_curvature.return_value = False

        def read(values: array[float], offset: int) -> None:
            if offset == 0:
                values[:] = array("f", [1, 0, 0, 1] * 2)

        gpu.read_curvature.side_effect = read
        solver = DevicePreconditioner([Curvature([(2, 1)], .1, .5) for _ in range(2)])
        solver.drawn(1, False)
        with self.assertRaisesRegex(ArithmeticError, "network 1"):
            solver.invert(gpu)
        gpu.write_curvature.assert_not_called()
        self.assertTrue(solver.stale)

    @unittest.skipUnless(numpy is not None, "NumPy supplies the comparison")
    def test_native_recovery_matches_independent_layer_inverses(self) -> None:
        from elisa_learn._cpu import invert_curvature
        sizes = array("I", [3, 4, 7, 9, 34, 1])
        rng = numpy.random.default_rng(882)
        factors = []
        for rows in sizes:
            part = rng.normal(size=(rows, rows))
            factors.append((part @ part.T + numpy.eye(rows)).astype("f"))
        for block in (0, 1, 3, 64):
            expected = []
            for index, factor in enumerate(factors):
                matrix = factor.astype("d") / .75
                if index % 2 == 0:
                    scale = numpy.trace(matrix)
                damped = kept_blocks(matrix, block) + numpy.eye(len(matrix)) * (.2 * scale / len(matrix))
                expected.append((numpy.linalg.inv(damped) * (1 if index % 2 else scale)).ravel())
            values = numpy.concatenate([factor.ravel() for factor in factors])
            self.assertTrue(invert_curvature(values, sizes, block, .2, .75))
            numpy.testing.assert_allclose(values, numpy.concatenate(expected), rtol=1e-6, atol=1e-8)


@unittest.skipUnless(numpy is not None, "NumPy supplies the comparison")
class CurvatureTests(unittest.TestCase):
    def test_host_fallback_preserves_device_indices_and_refreshes_only_stale_factors(self) -> None:
        curvatures = [Curvature([(2, 1)], .1 * (index + 1), .5) for index in range(4)]
        solver = DevicePreconditioner(curvatures)
        solver.drawn(1, False)
        gpu = mock.Mock()
        gpu.invert_curvature.side_effect = [True, False, True, False]
        reads, writes = [], {}

        def read(values: array[float], offset: int) -> None:
            network, within = divmod(offset, solver._stride)
            self.assertEqual(within, 0)
            reads.append(network)
            numpy.asarray(values).reshape(2, 2, 2)[:] = numpy.eye(2) * (network + 1)

        def write(values: array[float], offset: int) -> None:
            network, within = divmod(offset, solver._stride)
            self.assertEqual(within, solver._factors)
            writes[network] = numpy.array(values).reshape(2, 2, 2)

        gpu.read_curvature.side_effect = read
        gpu.write_curvature.side_effect = write
        solver.invert(gpu)
        self.assertEqual(reads, [1, 3])
        self.assertEqual(set(writes), {1, 3})
        for network, (left, right) in writes.items():
            inverse = numpy.eye(2) / (1 + curvatures[network].damping)
            numpy.testing.assert_allclose(left, 2 * inverse)
            numpy.testing.assert_allclose(right, inverse / (2 * (network + 1)))
        solver.refresh(gpu)
        solver.refresh(gpu)
        self.assertEqual(reads, [1, 3, 0, 1, 2, 3])
        curvatures[1].probes += 1
        solver.refresh(gpu)
        self.assertEqual(reads, [1, 3, 0, 1, 2, 3, 1])

    def test_the_step_is_the_damped_kronecker_step(self) -> None:
        curvature = probed()
        step = curvature.precondition(gradient(7))
        for got, want in zip(layer_steps(step), kronecker_steps(curvature, layer_steps(gradient(7)))):
            self.assertLess(numpy.abs(got - want).max(), 1e-5 * numpy.abs(want).max())

    def test_a_blocked_step_reads_each_factor_as_its_diagonal_blocks(self) -> None:
        """Blocks of one row keep only the diagonals; blocks of two keep the three-row factors whole and split the
        four-row one in halves. The factors keep the whole factors' diagonal blocks and zeroes elsewhere, and the
        step differs from the step of the whole factors."""
        for block in (1, 2):
            with self.subTest(block=block):
                curvature, whole = probed(block=block), probed()
                for kept, full in zip(curvature.left + curvature.right, whole.left + whole.right):
                    numpy.testing.assert_allclose(kept, kept_blocks(numpy.asarray(full), block), rtol=1e-14)
                step = curvature.precondition(gradient(7))
                wanted = kronecker_steps(curvature, layer_steps(gradient(7)), block)
                for got, want in zip(layer_steps(step), wanted):
                    self.assertLess(numpy.abs(got - want).max(), 1e-5 * numpy.abs(want).max())
                self.assertGreater(numpy.abs(numpy.asarray(step) - probed().precondition(gradient(7))).max(), 1e-3)

    def test_a_factor_splits_into_at_most_sixteen_blocks_the_last_taking_the_rows_left_over(self) -> None:
        for rows, block in ((10, 3), (5, 8), (100, 2)):
            values = numpy.random.default_rng(rows).standard_normal(2 * rows).astype(numpy.float32)
            blocked, whole = (Curvature([(rows, 1)], .1, .5, block=each) for each in (block, 0))
            for curvature in (blocked, whole):
                curvature.probe(values)
            kept = kept_blocks(numpy.asarray(whole.left[0]), block)
            numpy.testing.assert_allclose(blocked.left[0], kept, rtol=1e-13)
            self.assertLessEqual(numpy.count_nonzero(kept[0]), max(rows // 16, block))

    def test_a_factor_without_an_inverse_is_refused(self) -> None:
        curvature = Curvature([(2, 1)], damping=0.0, decay=.5)
        curvature.probe(array("f", [1, 1, 1, 1]))
        with self.assertRaisesRegex(ArithmeticError, "Cannot invert"):
            curvature.precondition(array("f", [1, 1, 1, 1]))
        with self.assertRaises(ValueError):
            curvature.probe(array("f", [1, 1, 1]))

    def test_the_step_follows_each_new_probe_and_damping(self) -> None:
        """A curvature that has stepped before takes the step a fresh one with the same probes and damping takes."""
        used = probed()
        used.precondition(gradient(7))
        used.probe(gradient(5))
        fresh = probed()
        fresh.probe(gradient(5))
        self.assertEqual(list(used.precondition(gradient(8))), list(fresh.precondition(gradient(8))))
        used.kept()
        fresh = probed()
        fresh.probe(gradient(5))
        fresh.damping = used.damping
        self.assertEqual(list(used.precondition(gradient(8))), list(fresh.precondition(gradient(8))))

    def test_the_inverses_are_kept_between_the_probes_they_are_taken_after(self) -> None:
        """With invert_every=2 the factors are inverted after the first probe and every second one from it, and after
        a change of damping: between those, a step keeps the inverses taken last, so it is the step a curvature that
        stopped probing there takes."""
        sparse = Curvature(SHAPES, damping=.5, decay=.9, invert_every=2)
        counts = []
        for seed in range(5):
            sparse.probe(gradient(seed))
            counts.append(sparse.inversions)
        self.assertEqual(counts, [1, 1, 2, 2, 3])
        stepped = Curvature(SHAPES, damping=.5, decay=.9, invert_every=2)
        for seed in range(3):
            stepped.probe(gradient(seed))
            stepped.precondition(gradient(7))
        stepped.probe(gradient(3))
        self.assertEqual(list(stepped.precondition(gradient(8))), list(probed().precondition(gradient(8))))
        stepped.kept()
        fresh = Curvature(SHAPES, damping=stepped.damping, decay=.9)
        for seed in range(4):
            fresh.probe(gradient(seed))
        self.assertEqual(list(stepped.precondition(gradient(8))), list(fresh.precondition(gradient(8))))

    def test_networks_stepped_together_step_as_each_would_alone(self) -> None:
        """Each network's step from the products taken for all networks is the step its own curvature gives."""
        curvatures = [probed(step_bound=.3) for _ in range(3)]
        curvatures[1].probe(gradient(4))
        curvatures[2].kept()
        together = Preconditioner(curvatures).steps([gradient(seed) for seed in (7, 8, 9)])
        for curvature, seed, step in zip(curvatures, (7, 8, 9), together):
            alone = numpy.asarray(curvature.precondition(gradient(seed)))
            self.assertLess(numpy.abs(numpy.asarray(step) - alone).max(), 1e-6 * numpy.abs(alone).max())

    def test_a_layer_step_above_the_bound_is_scaled_down_to_it(self) -> None:
        free = list(layer_steps(probed().precondition(gradient(7))))
        sizes = [float(numpy.sqrt(numpy.mean(step ** 2))) for step in free]
        bound = (min(sizes) + max(sizes)) / 2
        bounded = list(layer_steps(probed(step_bound=bound).precondition(gradient(7))))
        for size, one, other in zip(sizes, free, bounded):
            if size > bound:
                self.assertAlmostEqual(float(numpy.sqrt(numpy.mean(other ** 2))), bound, places=6)
                self.assertLess(numpy.abs(other * size / bound - one).max(), 1e-5 * numpy.abs(one).max())
            else:
                self.assertTrue(numpy.array_equal(one, other))

    def test_kept_steps_lower_the_damping_only_to_the_floor(self) -> None:
        curvature = probed(damping_floor=.1)
        for _ in range(10):
            curvature.kept()
        self.assertAlmostEqual(curvature.damping, .1)
        curvature.refused()
        self.assertAlmostEqual(curvature.damping, .4)
        self.assertEqual(Curvature(SHAPES, damping=.01, decay=.9, damping_floor=.1).damping, .1)
        unfloored = probed()
        for _ in range(100):
            unfloored.kept()
        self.assertLess(unfloored.damping, 1e-6)


if __name__ == "__main__":
    unittest.main()

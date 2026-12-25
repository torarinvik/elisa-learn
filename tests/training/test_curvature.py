"""The steps of a Kronecker-factored curvature that the library takes on the processor: the damped step and its bound."""

from __future__ import annotations

from array import array
from ctypes import c_double, c_uint32
from typing import TYPE_CHECKING, Any
import unittest

try:
    import numpy
except ImportError:
    numpy = None

from elisa_learn._gpu_training._curvature import Curvature
from elisa_learn._library_calls import lend, quick
from elisa_learn.networks._dense_network import described_counts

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


def described(shapes: list[tuple[int, int]]) -> array[int]:
    """The network as the library describes it: a batch, no steps, and its widths and activations."""
    widths = [shapes[0][1], *(outputs for outputs, _ in shapes)]
    return described_counts(1, widths, [0] * len(shapes))


class Divided:
    """A curvature of one network, folded and inverted by the library a step at a time."""

    def __init__(self, shapes: list[tuple[int, int]], damping: float, decay: float, step_bound: float = 0.0, block: int = 0) -> None:
        self.counts, self.block, self.decay, self.step_bound = described(shapes), block, decay, step_bound
        self.kept = Curvature(shapes, array("d", bytes(8 * quick("curvature_values")(*lend(self.counts)))), damping, 0)

    def probe(self, gradient: NDArray[Any]) -> int:
        """Take in one gradient, and answer the library's status."""
        self.kept = self.kept._replace(probes=self.kept.probes + 1)
        return quick("curvature_fold")(*lend(self.counts), *lend(self.kept.factors), *lend(array("f", gradient)),
                                       c_double(self.decay), c_uint32(self.block))

    @property
    def correction(self) -> float:
        return 1 - self.decay ** self.kept.probes

    def step(self, gradient: NDArray[Any]) -> array[float]:
        inverses, step = array("d", bytes(8 * len(self.kept.factors))), array("f", bytes(4 * len(gradient)))
        if quick("curvature_invert")(*lend(self.counts), *lend(self.kept.factors), *lend(inverses), c_double(self.kept.damping),
                                     c_double(self.correction), c_uint32(self.block)):
            raise ArithmeticError("the library found no inverse")
        assert quick("curvature_divide")(*lend(self.counts), *lend(inverses), *lend(array("f", gradient)), *lend(step),
                                         c_double(self.step_bound)) == 0
        return step


def probed(**options: Any) -> Divided:
    """A curvature that has taken three probes."""
    curvature = Divided(SHAPES, damping=.5, decay=.9, **options)
    for seed in range(3):
        assert curvature.probe(gradient(seed)) == 0
    return curvature


def kept_blocks(factor: NDArray[Any], block: int) -> NDArray[Any]:
    """The factor with every value outside its diagonal blocks zeroed: rows // block blocks, at least one and at most
    sixteen, each of the rows divided by the count of blocks, the last also the rows left over; zero keeps it whole."""
    rows = len(factor)
    count = min(max(rows // block, 1), 16) if block > 0 else 1
    part = numpy.minimum(numpy.arange(rows) // (rows // count), count - 1)
    return numpy.where(part[:, None] == part[None, :], factor, 0.0)


def kronecker_steps(curvature: Divided, matrices: Iterable[NDArray[Any]], block: int = 0) -> Iterator[NDArray[Any]]:
    """Each layer's damped Kronecker step for its part of a gradient, each factor read as its diagonal blocks alone."""
    kept = curvature.kept
    for layer, matrix in enumerate(matrices):
        left, right = (numpy.asarray(factors[layer]) / curvature.correction for factors in (kept.left, kept.right))
        scale = numpy.trace(left)
        left, right = (factor + kept.damping * scale / len(factor) * numpy.eye(len(factor))
                       for factor in (left, right))
        yield scale * numpy.linalg.inv(kept_blocks(left, block)) @ matrix @ numpy.linalg.inv(kept_blocks(right, block))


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
    def test_the_step_is_the_damped_kronecker_step(self) -> None:
        curvature = probed()
        step = curvature.step(gradient(7))
        for got, want in zip(layer_steps(step), kronecker_steps(curvature, layer_steps(gradient(7)))):
            self.assertLess(numpy.abs(got - want).max(), 1e-5 * numpy.abs(want).max())

    def test_a_blocked_step_reads_each_factor_as_its_diagonal_blocks(self) -> None:
        """Blocks of one row keep only the diagonals; blocks of two keep the three-row factors whole and split the
        four-row one in halves. The factors keep the whole factors' diagonal blocks and zeroes elsewhere, and the
        step differs from the step of the whole factors."""
        for block in (1, 2):
            with self.subTest(block=block):
                curvature, whole = probed(block=block), probed()
                for kept, full in zip(curvature.kept.left + curvature.kept.right, whole.kept.left + whole.kept.right):
                    numpy.testing.assert_allclose(kept, kept_blocks(numpy.asarray(full), block), rtol=1e-14)
                step = curvature.step(gradient(7))
                wanted = kronecker_steps(curvature, layer_steps(gradient(7)), block)
                for got, want in zip(layer_steps(step), wanted):
                    self.assertLess(numpy.abs(got - want).max(), 1e-5 * numpy.abs(want).max())
                self.assertGreater(numpy.abs(numpy.asarray(step) - probed().step(gradient(7))).max(), 1e-3)

    def test_a_factor_splits_into_at_most_sixteen_blocks_the_last_taking_the_rows_left_over(self) -> None:
        for rows, block in ((10, 3), (5, 8), (100, 2)):
            values = numpy.random.default_rng(rows).standard_normal(2 * rows).astype(numpy.float32)
            blocked, whole = (Divided([(rows, 1)], .1, .5, block=each) for each in (block, 0))
            for curvature in (blocked, whole):
                curvature.probe(values)
            kept = kept_blocks(numpy.asarray(whole.kept.left[0]), block)
            numpy.testing.assert_allclose(blocked.kept.left[0], kept, rtol=1e-13)
            self.assertLessEqual(numpy.count_nonzero(kept[0]), max(rows // 16, block))

    def test_a_factor_without_an_inverse_is_refused(self) -> None:
        curvature = Divided([(2, 1)], damping=0.0, decay=.5)
        self.assertEqual(curvature.probe(numpy.ones(4, "f")), 0)
        with self.assertRaises(ArithmeticError):
            curvature.step(numpy.ones(4, "f"))
        self.assertEqual(curvature.probe(numpy.ones(3, "f")), 1)

    def test_a_layer_step_above_the_bound_is_scaled_down_to_it(self) -> None:
        free = list(layer_steps(probed().step(gradient(7))))
        sizes = [float(numpy.sqrt(numpy.mean(step ** 2))) for step in free]
        bound = (min(sizes) + max(sizes)) / 2
        bounded = list(layer_steps(probed(step_bound=bound).step(gradient(7))))
        for size, one, other in zip(sizes, free, bounded):
            if size > bound:
                self.assertAlmostEqual(float(numpy.sqrt(numpy.mean(other ** 2))), bound, places=6)
                self.assertLess(numpy.abs(other * size / bound - one).max(), 1e-5 * numpy.abs(one).max())
            else:
                self.assertTrue(numpy.array_equal(one, other))


if __name__ == "__main__":
    unittest.main()

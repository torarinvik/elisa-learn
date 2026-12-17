"""The Gauss-Newton step of block learning: the damped Kronecker-factored step, its floor and its bound."""
import unittest
from unittest import mock

try:
    import numpy
except ImportError:
    numpy = None

from elisa_latent_equilibrium._gpu_training._blocks import BlockLearner
from elisa_latent_equilibrium._gpu_training._curvature import Curvature, DevicePreconditioner, Preconditioner, diagonal_blocks

# Two layers, as (outputs, inputs): each gradient holds a layer's weights, then its biases.
SHAPES = [(3, 2), (2, 3)]
SIZE = sum(outputs * (inputs + 1) for outputs, inputs in SHAPES)


def gradient(seed):
    return numpy.random.default_rng(seed).standard_normal(SIZE).astype(numpy.float32)


def layer_steps(values):
    """Each layer's part of a step, as a matrix of outputs by inputs and one: the weights', then the biases'."""
    first, values = 0, numpy.asarray(values, dtype=numpy.float64)
    for outputs, inputs in SHAPES:
        weights = values[first:first + outputs * inputs].reshape(outputs, inputs)
        bias = values[first + outputs * inputs:first + outputs * (inputs + 1)]
        yield numpy.concatenate([weights, bias[:, None]], axis=1)
        first += outputs * (inputs + 1)


def probed(**options):
    """A curvature that has taken three probes."""
    curvature = Curvature(SHAPES, damping=.5, decay=.9, **options)
    for seed in range(3):
        curvature.probe(gradient(seed))
    return curvature


def kept_blocks(factor, block):
    """The factor with every value outside its diagonal blocks zeroed: rows // block blocks, at least one and at most
    sixteen, each of the rows divided by the count of blocks, the last also the rows left over; zero keeps it whole."""
    rows = len(factor)
    count = min(max(rows // block, 1), 16) if block > 0 else 1
    part = numpy.minimum(numpy.arange(rows) // (rows // count), count - 1)
    return numpy.where(part[:, None] == part[None, :], factor, 0.0)


def kronecker_steps(curvature, matrices, block=0):
    """Each layer's damped Kronecker step for its part of a gradient, each factor read as its diagonal blocks alone."""
    correction = 1 - curvature.decay ** curvature.probes
    for layer, matrix in enumerate(matrices):
        left, right = curvature.left[layer] / correction, curvature.right[layer] / correction
        scale = numpy.trace(left)
        left, right = (factor + curvature.damping * scale / len(factor) * numpy.eye(len(factor))
                       for factor in (left, right))
        yield scale * numpy.linalg.inv(kept_blocks(left, block)) @ matrix @ numpy.linalg.inv(kept_blocks(right, block))


class CurvatureSelectionTests(unittest.TestCase):
    def test_unavailable_host_solver_leaves_selection_retryable(self):
        model = mock.Mock()
        model._gpu.networks = 1
        model._gpu.keeps_curvature = True
        learner = BlockLearner(model)
        settings = dict(shapes=SHAPES, damping=.5, curvature_decay=.9, damping_floor=0.,
                        step_bound=None, curvature_block=0, invert_every=1)
        with mock.patch.dict("sys.modules", {"numpy": None}):
            with self.assertRaisesRegex(ModuleNotFoundError, "NumPy"):
                learner.preconditioner(settings)
            self.assertIsNone(learner.curvatures)
            settings["damping_floor"] = .01
            self.assertIsNotNone(learner.preconditioner(settings))


@unittest.skipUnless(numpy is not None, "the Gauss-Newton step needs NumPy")
class CurvatureTests(unittest.TestCase):
    def test_host_fallback_preserves_device_indices_and_refreshes_only_stale_factors(self):
        curvatures = [Curvature([(2, 1)], .1 * (index + 1), .5) for index in range(4)]
        solver = DevicePreconditioner(curvatures)
        solver.drawn(1, False)
        gpu = mock.Mock()
        gpu.invert_curvature.side_effect = [True, False, True, False]
        reads, writes = [], {}

        def read(values, offset):
            network, within = divmod(offset, solver._stride)
            self.assertEqual(within, 0)
            reads.append(network)
            values.reshape(2, 2, 2)[:] = numpy.eye(2) * (network + 1)

        def write(values, offset):
            network, within = divmod(offset, solver._stride)
            self.assertEqual(within, solver._factors)
            writes[network] = values.reshape(2, 2, 2).copy()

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
        self.assertEqual(reads, [1, 3, 0, 2])
        curvatures[1].probes += 1
        solver.refresh(gpu)
        self.assertEqual(reads, [1, 3, 0, 2, 1])

    def test_the_step_is_the_damped_kronecker_step(self):
        curvature = probed()
        step = curvature.precondition(gradient(7))
        for got, want in zip(layer_steps(step), kronecker_steps(curvature, layer_steps(gradient(7)))):
            self.assertLess(numpy.abs(got - want).max(), 1e-5 * numpy.abs(want).max())

    def test_a_blocked_step_reads_each_factor_as_its_diagonal_blocks(self):
        """Blocks of one row keep only the diagonals; blocks of two keep the three-row factors whole and split the
        four-row one in halves. The factors keep the whole factors' diagonal blocks and zeroes elsewhere, and the
        step differs from the step of the whole factors."""
        for block in (1, 2):
            with self.subTest(block=block):
                curvature, whole = probed(block=block), probed()
                for kept, full in zip(curvature.left + curvature.right, whole.left + whole.right):
                    self.assertTrue(numpy.array_equal(kept, kept_blocks(full, block)))
                step = curvature.precondition(gradient(7))
                wanted = kronecker_steps(curvature, layer_steps(gradient(7)), block)
                for got, want in zip(layer_steps(step), wanted):
                    self.assertLess(numpy.abs(got - want).max(), 1e-5 * numpy.abs(want).max())
                self.assertGreater(numpy.abs(numpy.asarray(step) - probed().precondition(gradient(7))).max(), 1e-3)

    def test_a_factor_splits_into_at_most_sixteen_blocks_the_last_taking_the_rows_left_over(self):
        self.assertEqual(diagonal_blocks(10, 3), [(0, 3), (3, 6), (6, 10)])
        self.assertEqual(diagonal_blocks(5, 8), [(0, 5)])
        self.assertEqual(diagonal_blocks(5, 0), [(0, 5)])
        many = diagonal_blocks(100, 2)
        self.assertEqual((len(many), many[0], many[-1]), (16, (0, 6), (90, 100)))

    def test_the_step_follows_each_new_probe_and_damping(self):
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

    def test_the_inverses_are_kept_between_the_probes_they_are_taken_after(self):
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

    def test_networks_stepped_together_step_as_each_would_alone(self):
        """Each network's step from the products taken for all networks is the step its own curvature gives."""
        curvatures = [probed(step_bound=.3) for _ in range(3)]
        curvatures[1].probe(gradient(4))
        curvatures[2].kept()
        together = Preconditioner(curvatures).steps([gradient(seed) for seed in (7, 8, 9)])
        for curvature, seed, step in zip(curvatures, (7, 8, 9), together):
            alone = numpy.asarray(curvature.precondition(gradient(seed)))
            self.assertLess(numpy.abs(numpy.asarray(step) - alone).max(), 1e-6 * numpy.abs(alone).max())

    def test_a_layer_step_above_the_bound_is_scaled_down_to_it(self):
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

    def test_kept_steps_lower_the_damping_only_to_the_floor(self):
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

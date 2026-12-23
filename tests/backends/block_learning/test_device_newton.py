"""The Gauss-Newton step with its products on the device, on CUDA, ROCm and Metal: to rounding as with the host's."""

from __future__ import annotations

import importlib.util
from math import sin
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_learn import GLEPopulation, MultilayerGLE
from elisa_learn._gpu_training import _blocks, _curvature
from elisa_learn._gpu_training._gpu import GPUTraining

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from ctypes import CDLL

    import numpy

    from elisa_learn._gpu_training._curvature import Curvature
    from elisa_learn._types import Checkpoint, Dynamics

ON_DEVICE = BLOCK_DEVICE in ("cuda", "rocm", "metal") and importlib.util.find_spec("numpy") is not None
NETWORKS, BATCH, WIDTHS, STEPS = 2, 3, (2, 7, 5, 3), 40
# A hidden layer too wide for the kernels that take a narrow layer's products: the matrix library takes them.
WIDE_WIDTHS = (2, 140, 3)
# Hidden layers wide enough for the device's solver to invert their factors. Two layers in a row share their
# sizes, so one call of the solver decomposes both layers' factors, beside the calls for the first
# layer's and the last one's.
SOLVED_WIDTHS = (2, 260, 260, 260, 3)
# Hidden layers whose factors, of 2,050 and 2,051 rows, the ROCm driver decomposes in four diagonal blocks, three
# of 512 rows (BLOCK in newton/hip_inverse.elisa) and the last of the rest, instead of whole.
SPLIT_WIDTHS = (2, 2050, 2050, 3)
# The fewest neurons and inputs of a layer whose fold and step take half-precision products, each driver's
# NEWTON_HALVED_FROM and Metal's NewtonHalves::HALVED_FROM, and hidden layers wide enough for the layers between them
# to take such products.
HALVED_FROM = {"cuda": 256, "rocm": 1024, "metal": 512}.get(BLOCK_DEVICE, 256)
HALVED_WIDTHS = (2, HALVED_FROM + 4, HALVED_FROM + 4, HALVED_FROM + 4, 3)
INTEGRATION: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
NEWTON: dict[str, Any] = dict(optimizer="gauss_newton", eta=1.0, probe_every=2, boundary="zero")
# The damping floor train_blocks takes unless told otherwise.
DAMPING_FLOOR = .01
# A half-precision operand keeps eleven significant bits, and a step's two products read four narrowed operands, so
# one step's moves agree with the host's double-precision ones to a few parts in a thousand of the largest move. The
# check allows one part in a hundred; a misplaced operand or scale would miss by far more.
HALF_RELATIVE = 1e-2
# The share of itself by which every diagonal value of a damped factor of n rows is raised, times n, when the device
# inverts a network's factors anew after its decomposition failed: NewtonCover::SHARE in newton_layout.elisa.
COVER_SHARE = 2.0 ** -21
# Layers whose factors are 256 and 257 rows wide, which the solver inverts, and 5 and 8, which the kernels invert:
# sizes for which factors of ones and their raised diagonals are exact in single precision.
COVERED_WIDTHS = (4, 256, 8)
# How far the single-precision device's losses and parameters of a network of SPLIT_WIDTHS may lie from the host's,
# relative to the largest of them. With a damping of one its wide factors have a condition number of a few thousand,
# a single-precision inverse is good to that times the unit rounding, 2^-24, and the second of the two calls steps
# from where the first left the parameters: this allows a few times what that comes to, and a misplaced block would
# miss by far more.
WIDE_RELATIVE = 1e-3
# How far the factors the device keeps for such a network may lie from the host's, relative to the largest value of
# each. A factor's value is a sum over a layer's rates or credits, and a single-precision sum of n terms may be off
# by n times the unit rounding; the widest factor here sums over 2,051 inputs, and this allows four times that.
WIDE_FACTORS_RELATIVE = 4 * (SPLIT_WIDTHS[1] + 1) * 2.0 ** -24
# As COVERED_WIDTHS, with factors of 2,048 and 2,049 rows, which the ROCm driver decomposes in four diagonal blocks.
COVERED_SPLIT_WIDTHS = (4, 2048, 8)
# The fewest rows of a factor the device's solver inverts: NewtonInversion::SOLVED_FROM in newton_layout.elisa.
SOLVED_FROM = 256
# How far a covered factor's inverse may lie from double precision's, relative to its largest value: a hundredth,
# which an inverse taken without the cover, or with a misplaced one, misses by far.
COVERED_RELATIVE = 1e-2
# The last diagonal value of a wide diagonal factor whose others are ones: positive definite, with a condition number of
# 2^24, the reach of single precision's significant bits, which a Cholesky decomposition of a diagonal factor still
# takes to a few roundings.
ILL_CONDITIONED_LEAST = 2.0 ** -24


class LibraryWithoutStep:
    """A backend library that says its device cannot run the Gauss-Newton step, as Metal's does on a device that
    cannot build the step's kernels; every other entry point is the library's own."""

    def __init__(self, library: CDLL) -> None:
        self._library = library

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - any of the library's functions
        return getattr(self._library, name)

    @staticmethod
    def elisa_gpu_keeps_curvature(handle: int) -> int:
        return 0


def inputs_of(network: int = 0, widths: tuple[int, ...] = WIDTHS) -> list[list[list[float]]]:
    return [[[sin(.7 * step + sample + feature + network) for feature in range(widths[0])] for sample in range(BATCH)]
            for step in range(STEPS)]


def targets_of(network: int = 0, widths: tuple[int, ...] = WIDTHS) -> list[list[list[float]]]:
    return [[[.5 * sin(.3 * step + 2 * sample + output - network) for output in range(widths[-1])]
             for sample in range(BATCH)] for step in range(STEPS)]


def parameters(checkpoint: Checkpoint) -> list[float]:
    """Every weight and bias of one network's checkpoint, in order."""
    return [value for layer in checkpoint["layers"] for name in ("weights", "bias") for value in layer[name]]


def factors_of(curvature: Curvature | None) -> list[numpy.ndarray]:
    """A curvature's factors: every layer's over its neurons, then every layer's over its inputs."""
    import numpy
    assert curvature is not None
    return [numpy.asarray(factor) for factor in curvature.left + curvature.right]


def diagonal_blocks(rows: int, block: int) -> list[tuple[int, int]]:
    """The first and last-plus-one row of each diagonal block of a factor kept as blocks of about `block` rows: at
    most sixteen, the last with the rows left over. Zero keeps the factor whole."""
    count = min(max(rows // block, 1), 16) if block > 0 else 1
    each = rows // count
    return [(part * each, rows if part == count - 1 else (part + 1) * each) for part in range(count)]


# A pause has Python take the blocks one device call at a time, where these tests can watch the calls.
WATCHED: dict[str, Any] = dict(before_step=lambda pause: None)


def trained(on_device: bool, block: int, widths: tuple[int, ...] = WIDTHS, calls: int = 3,
            **options: object) -> tuple[list[float], list[float], Curvature | None]:
    """A network's losses, parameters and curvature after `calls` calls on the same sequence, its Gauss-Newton
    products taken on the device or by the host. Fails unless the device took them where `on_device` and the damping
    floor allow it and the host took them otherwise, so that no comparison here can pass on two runs of the host's
    products, as it would on a backend that kept no curvature."""
    with mock.patch.object(_blocks, "_DEVICE_STEP", on_device):
        model, losses = MultilayerGLE.from_widths(BATCH, widths, seed=0, device=BLOCK_DEVICE), []
        for _ in range(calls):
            model.reset_state()
            losses.append(model.train_blocks(inputs_of(), targets_of(), block=block, **{**NEWTON, **options},
                                             **INTEGRATION))
    kept = isinstance(model._block_learner._preconditioner, _curvature.DevicePreconditioner)
    allowed = on_device and options.get("damping_floor", DAMPING_FLOOR) >= _curvature.DEVICE_DAMPING_FLOOR
    if kept != allowed:
        raise AssertionError(f"the {BLOCK_DEVICE} device {'took' if kept else 'left'} the Gauss-Newton products")
    return losses, parameters(model.state_dict()), model._block_learner.curvature


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
@unittest.skipUnless(ON_DEVICE, "the device's Gauss-Newton products need a GPU host, and NumPy")
class DeviceNewton(unittest.TestCase):
    def assert_close(self, one: Sequence[float], other: list[float], places: int, message: str) -> None:
        self.assertEqual(len(one), len(other), msg=message)
        for left, right in zip(one, other):
            self.assertAlmostEqual(left, right, places=places, msg=message)

    def test_the_device_steps_as_the_host_does(self) -> None:
        """Whole blocks and blocks with a short last one; bounded steps and free ones, the free ones damped
        until the loss falls; with the trust region, whose damping changes between probes, and without; inverting
        after every probe and after fewer; and the empirical Fisher, which folds the block's own gradient."""
        fisher = dict(optimizer="empirical_fisher")
        choices = ({}, dict(step_bound=None, eta=.02, damping=1.0), dict(step_bound=.002), dict(trust=True),
                   dict(probe_every=1), dict(probe_every=1, invert_every=2), dict(trust=True, invert_every=3),
                   fisher, dict(fisher, probe_every=1, invert_every=2), dict(fisher, trust=True))
        for block in (STEPS, 17):
            options: dict[str, Any]
            for options in choices:
                with self.subTest(block=block, **options):
                    losses, weights, _ = trained(True, block, **options)
                    expected_losses, expected_weights, _ = trained(False, block, **options)
                    self.assert_close(losses, expected_losses, 5, "losses")
                    self.assert_close(weights, expected_weights, 4, "parameters")

    def test_wide_layers_step_through_the_matrix_library_as_the_host_does(self) -> None:
        options: dict[str, Any]
        for options in ({}, dict(trust=True)):
            with self.subTest(**options):
                losses, weights, _ = trained(True, STEPS, WIDE_WIDTHS, **options)
                expected_losses, expected_weights, _ = trained(False, STEPS, WIDE_WIDTHS, **options)
                self.assert_close(losses, expected_losses, 5, "losses")
                self.assert_close(weights, expected_weights, 4, "parameters")

    def test_wide_layers_step_with_half_products_as_the_host_does_to_half_precision(self) -> None:
        """With half-precision products a wide layer's step narrows its operands, so each parameter's move in one
        call's step agrees with the host's double-precision step to half precision; a damping of one keeps the
        solver's inverses close to the host's. One call keeps the comparison to the step's own rounding: each later
        call trains from parameters the step moved, which spreads that rounding through the network. Inverses kept as
        two diagonal blocks, the last longer by the rows left over and by the padding, take a product a block. The
        empirical Fisher folds the block's own gradient through the same half-precision fold. Its factor of n rows is
        near the gradient's rank, so its inverse narrowed to half precision loses precision roughly by
        n / (rank * damping) in the small values the step reads; a damping of four keeps that inside the bound."""
        start = parameters(MultilayerGLE.from_widths(BATCH, HALVED_WIDTHS, seed=0, device=BLOCK_DEVICE).state_dict())
        cases = (dict(damping=1.0, curvature_block=0), dict(damping=1.0, curvature_block=HALVED_FROM // 2 + 1),
                 dict(damping=4.0, curvature_block=0, optimizer="empirical_fisher"))
        case: dict[str, Any]
        for case in cases:
            with self.subTest(**case):
                options: dict[str, Any] = dict(matrix_precision="half", calls=1, **case)
                losses, weights, _ = trained(True, STEPS, HALVED_WIDTHS, **options)
                expected_losses, expected_weights, _ = trained(False, STEPS, HALVED_WIDTHS, **options)
                self.assert_relatively_close(losses, expected_losses, "losses")
                self.assert_relatively_close([end - begun for end, begun in zip(weights, start)],
                                             [end - begun for end, begun in zip(expected_weights, start)], "moves")

    def test_half_steps_between_inversions_step_as_steps_that_narrow_the_inverses_anew(self) -> None:
        """A wide layer's inverses are narrowed once after each inversion, and every half-precision step until the
        next one reads them. A write to the curvature buffer makes the next step narrow them anew, so writing a
        value back over itself before every step must leave every step as it was. Four blocks a call, a probe every
        other block, have two steps read inverses an earlier step narrowed. Metal narrows them as it inverts them,
        and anew at the next half-precision move after a write, which must leave every step as it was too."""
        import numpy
        options: dict[str, Any]
        options, written, newton = dict(damping=1.0, matrix_precision="half", calls=1), [], GPUTraining.newton

        def narrowed_anew(training: GPUTraining, move: int, *arguments: Any) -> None:
            if move == _curvature._HALF_STEP:
                value = numpy.empty(1, dtype=numpy.float32)
                training.read_curvature(value, 0)
                training.write_curvature(value, 0)
                written.append(move)
            return newton(training, move, *arguments)

        with mock.patch.object(GPUTraining, "newton", narrowed_anew):
            losses, weights, _ = trained(True, STEPS // 4, HALVED_WIDTHS, **options, **WATCHED)
        self.assertEqual(len(written), 4)
        expected_losses, expected_weights, _ = trained(True, STEPS // 4, HALVED_WIDTHS, **options)
        self.assert_close(losses, expected_losses, 6, "losses")
        self.assert_close(weights, expected_weights, 6, "parameters")

    def assert_relatively_close(self, one: list[float], other: list[float], message: str,
                                relative: float = HALF_RELATIVE) -> None:
        """Each pair of values within `relative` of the larger of the pair's values and the largest value."""
        self.assertEqual(len(one), len(other), msg=message)
        largest = max(abs(value) for value in one + other)
        for left, right in zip(one, other):
            self.assertLessEqual(abs(left - right), relative * max(abs(left), abs(right), largest), msg=message)

    def test_the_device_inverts_as_the_host_does(self) -> None:
        """The device's inverses are single precision: a block of threads' for narrow factors, the solver's for wide
        ones."""
        for widths in (WIDTHS, WIDE_WIDTHS):
            options: dict[str, Any]
            for options in ({}, dict(trust=True)):
                with self.subTest(widths=widths, **options):
                    losses, weights, curvature = trained(True, STEPS, widths, **options)
                    expected_losses, expected_weights, expected = trained(False, STEPS, widths, **options)
                    self.assert_close(losses, expected_losses, 5, "losses")
                    self.assert_close(weights, expected_weights, 4, "parameters")
                    for kept, known in zip(factors_of(curvature), factors_of(expected)):
                        self.assertLess(float(abs(kept - known).max()), 1e-4 * float(abs(known).max()))

    def test_the_solver_inverts_layers_that_share_their_sizes_as_the_host_does(self) -> None:
        """A damping of one keeps the wide factors well conditioned in single precision, so the device's inverses
        give the host's step to rounding; every inversion has to be the device's own, none left to the host."""
        inversions, invert = [], GPUTraining.invert_curvature

        def recorded(training: GPUTraining, *arguments: Any) -> bool:
            inversions.append(invert(training, *arguments))
            return inversions[-1]

        with mock.patch.object(GPUTraining, "invert_curvature", recorded):
            losses, weights, curvature = trained(True, STEPS, SOLVED_WIDTHS, damping=1.0, **WATCHED)
        self.assertTrue(inversions and all(inversions), msg=f"the device's inversions returned {inversions}")
        expected_losses, expected_weights, expected = trained(False, STEPS, SOLVED_WIDTHS, damping=1.0)
        self.assert_close(losses, expected_losses, 5, "losses")
        self.assert_close(weights, expected_weights, 4, "parameters")
        for kept, known in zip(factors_of(curvature), factors_of(expected)):
            self.assertLess(float(abs(kept - known).max()), 1e-4 * float(abs(known).max()))

    def test_the_solver_inverts_factors_a_driver_decomposes_in_blocks_as_the_host_does(self) -> None:
        """Factors of more rows than the ROCm driver has its solver decompose whole, kept whole, so that driver takes
        them in four blocks of its own. Every inversion has to be the device's own, and the step the host's to
        rounding: the first call steps with the inverses it took, and the second from where that step left the
        parameters. Losses and parameters are held to WIDE_RELATIVE of the largest, and the kept factors to
        WIDE_FACTORS_RELATIVE, since single precision's rounding grows with the width."""
        inversions, invert = [], GPUTraining.invert_curvature

        def recorded(training: GPUTraining, *arguments: Any) -> bool:
            inversions.append(invert(training, *arguments))
            return inversions[-1]

        with mock.patch.object(GPUTraining, "invert_curvature", recorded):
            losses, weights, curvature = trained(True, STEPS, SPLIT_WIDTHS, calls=2, damping=1.0, **WATCHED)
        self.assertTrue(inversions and all(inversions), msg=f"the device's inversions returned {inversions}")
        expected_losses, expected_weights, expected = trained(False, STEPS, SPLIT_WIDTHS, calls=2, damping=1.0)
        self.assert_relatively_close(losses, expected_losses, "losses", WIDE_RELATIVE)
        self.assert_relatively_close(weights, expected_weights, "parameters", WIDE_RELATIVE)
        for kept, known in zip(factors_of(curvature), factors_of(expected)):
            self.assertLess(float(abs(kept - known).max()), WIDE_FACTORS_RELATIVE * float(abs(known).max()))

    def test_the_device_inverts_diagonal_blocks_as_the_host_does(self) -> None:
        """Factors kept as diagonal blocks: narrow ones in blocks of about two rows, the kernels' to fold and invert,
        and wide ones in two blocks or in sixteen, the most, the matrix library's to fold and the solver's to invert,
        each with a longer last block where the rows do not divide evenly; every inversion has to be the device's
        own, and the factors keep zeroes outside their blocks as the host's do."""
        inversions, invert = [], GPUTraining.invert_curvature

        def recorded(training: GPUTraining, *arguments: Any) -> bool:
            inversions.append(invert(training, *arguments))
            return inversions[-1]

        for widths, block in ((WIDTHS, 2), (SOLVED_WIDTHS, 100), (SOLVED_WIDTHS, 8)):
            with self.subTest(widths=widths, block=block):
                inversions.clear()
                options: dict[str, Any] = dict(damping=1.0, curvature_block=block)
                with mock.patch.object(GPUTraining, "invert_curvature", recorded):
                    losses, weights, curvature = trained(True, STEPS, widths, **options, **WATCHED)
                self.assertTrue(inversions and all(inversions), msg=f"the device's inversions returned {inversions}")
                expected_losses, expected_weights, expected = trained(False, STEPS, widths, **options)
                self.assert_close(losses, expected_losses, 5, "losses")
                self.assert_close(weights, expected_weights, 4, "parameters")
                for kept, known in zip(factors_of(curvature), factors_of(expected)):
                    self.assertLess(float(abs(kept - known).max()), 1e-4 * float(abs(known).max()))
                    self.assertEqual(int((known == 0).sum()), int((kept == 0).sum()))

    def test_the_host_inverts_what_the_device_refuses(self) -> None:
        with mock.patch.object(GPUTraining, "invert_curvature", return_value=False) as refused:
            losses, weights, _ = trained(True, STEPS, **WATCHED)
        self.assertTrue(refused.called)
        expected_losses, expected_weights, _ = trained(False, STEPS)
        self.assert_close(losses, expected_losses, 5, "losses")
        self.assert_close(weights, expected_weights, 4, "parameters")

    def test_the_device_inverts_anew_with_raised_diagonals_the_factors_it_refused(self) -> None:
        """A factor of ones is singular, so the first decomposition meets a zero pivot and refuses the network's
        factors. Taken anew, every diagonal value of a damped factor of n rows is multiplied by one plus n times the
        cover's share, and the device inverts that itself instead of leaving it to the host."""
        import numpy
        self.assert_inverted_anew(lambda size: numpy.full((size, size), 1 / 256))

    def test_a_wide_factor_the_solver_alone_refuses_is_inverted_anew_with_raised_diagonals(self) -> None:
        """The narrow factors are positive definite here, so only the solver's decomposition of the wide singular
        ones refuses the network's factors: the device must read the solver's report to take them anew."""
        import numpy
        self.assert_inverted_anew(lambda size: numpy.full((size, size), 1 / 256) if size >= 256
                                  else numpy.eye(size) / 256)

    def test_a_refused_block_past_the_first_is_inverted_anew_with_raised_diagonals(self) -> None:
        """Wide factors kept as two diagonal blocks, the first positive definite and the second singular, beside
        positive definite narrow ones: only the report of a block past the first refuses the network's factors, so
        the device must find it where the solver left it to take them anew."""
        import numpy
        rows = SOLVED_FROM // 2

        def factor_of(size: int) -> numpy.ndarray:
            if size < SOLVED_FROM:
                return numpy.eye(size) / 256
            matrix = numpy.zeros((size, size))
            matrix[:rows, :rows], matrix[rows:, rows:] = numpy.eye(rows) / 256, 1 / 256
            return matrix
        self.assert_inverted_anew(factor_of, rows)

    def test_a_factor_refused_past_its_first_rows_is_inverted_anew_with_raised_diagonals(self) -> None:
        """Wide factors whose first half of rows is positive definite and whose second half is singular, kept whole:
        a driver that decomposes them in diagonal blocks decomposes the first without complaint, so only what the
        solver reports of a later block refuses the network's factors."""
        import numpy

        def factor_of(size: int) -> numpy.ndarray:
            if size < SOLVED_FROM:
                return numpy.eye(size) / 256
            matrix, rows = numpy.zeros((size, size)), size // 2
            matrix[:rows, :rows], matrix[rows:, rows:] = numpy.eye(rows) / 256, 1 / 256
            return matrix
        self.assert_inverted_anew(factor_of, widths=COVERED_SPLIT_WIDTHS)

    def assert_inverted_anew(self, factor_of: Callable[..., Any], block: int = 0,
                             widths: tuple[int, int, int] = COVERED_WIDTHS) -> None:
        """Writes the factor `factor_of` gives for each factor's size over the factors of a network of `widths`,
        inverts them on the device without damping, as diagonal blocks of about `block` rows or whole for zero, and
        checks that the device took them anew with raised diagonals itself: each inverse is that of its damped
        factor, raised by the cover, block by block. Without damping, a factor over a layer's neurons is divided by
        its trace and one over its inputs is taken as it is."""
        import numpy
        model = MultilayerGLE.from_widths(BATCH, widths, seed=0, device=BLOCK_DEVICE)
        model.train_blocks(inputs_of(widths=widths), targets_of(widths=widths), block=STEPS, **NEWTON, **INTEGRATION)
        shapes = list(zip(widths[1:], widths[:-1]))
        matrices = [factor_of(size) for outputs, inputs in shapes for size in (outputs, inputs + 1)]
        factors = numpy.concatenate([matrix.ravel() for matrix in matrices]).astype(numpy.float32)
        model._gpu.write_curvature(factors, 0)
        self.assertTrue(model._gpu.invert_curvature(0, 0.0, 1.0, block))
        inverses, first = numpy.empty_like(factors), 0
        model._gpu.read_curvature(inverses, len(factors))
        for place, matrix in enumerate(matrices):
            size = len(matrix)
            damped = matrix / numpy.trace(matrix) if place % 2 == 0 else matrix
            raised = damped + numpy.diag(numpy.diag(damped)) * COVER_SHARE * size
            expected = numpy.zeros_like(raised)
            for begin, end in diagonal_blocks(size, block):
                expected[begin:end, begin:end] = numpy.linalg.inv(raised[begin:end, begin:end])
            inverse = inverses[first:first + size * size].reshape(size, size)
            self.assertLess(float(abs(inverse - expected).max()), COVERED_RELATIVE * float(abs(expected).max()),
                            msg=f"{size} rows")
            first += size * size

    @unittest.skipUnless(BLOCK_DEVICE == "metal", "only Metal inverts wide factors on the host's CPU")
    def test_metal_inverts_an_ill_conditioned_wide_factor_without_raising_its_diagonal(self) -> None:
        """A wide factor's least eigenvalue lies 2^-32 under its trace, yet the factor is positive definite, so the
        host's decomposition takes it and its inverse is kept: the factors are not taken anew."""
        self.assert_diagonal_inverses(ILL_CONDITIONED_LEAST)

    @unittest.skipUnless(BLOCK_DEVICE == "metal", "only Metal inverts wide factors on the host's CPU")
    def test_metal_inverts_each_diagonal_block_of_a_wide_factor_where_it_lies(self) -> None:
        """Wide factors kept as two diagonal blocks: the host must read each block within its factor's rows and
        write its inverse there, leaving the zeroes between the blocks, without raising any diagonal."""
        self.assert_diagonal_inverses(ILL_CONDITIONED_LEAST, SOLVED_FROM // 2)

    def assert_diagonal_inverses(self, least: float, block: int = 0) -> None:
        """Writes diagonal factors over a network's factors, the wide ones ones but for a last value of `least` and
        the narrow ones identities over 256, inverts them on the device without damping, as diagonal blocks of about
        `block` rows or whole for zero, and checks each inverse's diagonal against that of its damped factor to
        within 2^-16 of each value, and that its other values are zero. A diagonal factor's inverse is exact to a few
        roundings, while the cover would move each value of a wide one by 2^-13 of itself."""
        import numpy
        model = MultilayerGLE.from_widths(BATCH, COVERED_WIDTHS, seed=0, device=BLOCK_DEVICE)
        model.train_blocks(inputs_of(widths=COVERED_WIDTHS), targets_of(widths=COVERED_WIDTHS), block=STEPS,
                           **NEWTON, **INTEGRATION)
        shapes = list(zip(COVERED_WIDTHS[1:], COVERED_WIDTHS[:-1]))
        diagonals = [numpy.append(numpy.ones(size - 1), least) if size >= SOLVED_FROM else numpy.full(size, 1 / 256)
                     for outputs, inputs in shapes for size in (outputs, inputs + 1)]
        factors = numpy.concatenate([numpy.diag(diagonal).ravel() for diagonal in diagonals]).astype(numpy.float32)
        model._gpu.write_curvature(factors, 0)
        self.assertTrue(model._gpu.invert_curvature(0, 0.0, 1.0, block))
        inverses, first = numpy.empty_like(factors), 0
        model._gpu.read_curvature(inverses, len(factors))
        for place, diagonal in enumerate(diagonals):
            size = len(diagonal)
            damped = diagonal / diagonal.sum() if place % 2 == 0 else diagonal
            expected = 1 / damped
            inverse = inverses[first:first + size * size].reshape(size, size)
            self.assertLessEqual(float((abs(numpy.diag(inverse) - expected) / expected).max()), 2.0 ** -16,
                                 msg=f"{size} rows")
            self.assertEqual(int(numpy.count_nonzero(inverse - numpy.diag(numpy.diag(inverse)))), 0,
                             msg=f"{size} rows")
            first += size * size

    def test_a_chunk_between_a_block_and_a_move_leaves_the_move_its_table(self) -> None:
        """A move reads the table of layers the last block left. A chunk run between them writes a schedule of its
        own, which must leave the move's table as it was: a hold then copies the block's gradient into every layer's
        held matrix, a column for each neuron with its bias last, after the network's factors and their inverses and
        the working matrices of the layers before it."""
        import numpy
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        model.train_blocks(inputs_of(), targets_of(), block=STEPS, **NEWTON, **INTEGRATION)
        gradient, start = numpy.asarray(model._gpu.gradient()), 0
        model.train(inputs_of(), targets_of(), eta=.01, **INTEGRATION)
        model._gpu.newton(_curvature._HOLD)
        shapes = list(zip(WIDTHS[1:], WIDTHS[:-1]))
        first = 2 * sum(outputs * outputs + (inputs + 1) * (inputs + 1) for outputs, inputs in shapes)
        for outputs, inputs in shapes:
            held = numpy.empty((outputs, inputs + 1), dtype=numpy.float32)
            model._gpu.read_curvature(held.reshape(-1), first)
            bias = start + outputs * inputs
            self.assertTrue(numpy.array_equal(held[:, :-1].ravel(), gradient[start:bias]), msg=f"{outputs} neurons")
            self.assertTrue(numpy.array_equal(held[:, -1], gradient[bias:bias + outputs]), msg=f"{outputs} neurons")
            start = bias + outputs
            first += 2 * (inputs + 1) * outputs + 2

    def test_the_curvature_shows_the_factors_the_device_keeps(self) -> None:
        for widths in (WIDTHS, WIDE_WIDTHS):
            _, _, on_device = trained(True, STEPS, widths)
            _, _, on_host = trained(False, STEPS, widths)
            self.assertEqual(on_device.probes, on_host.probes)
            for kept, expected in zip(factors_of(on_device), factors_of(on_host)):
                scale = float(abs(expected).max())
                self.assertLess(float(abs(kept - expected).max()), 1e-4 * scale, msg=f"widths {widths}")

    def test_the_held_memory_counts_the_block_buffers_and_the_curvature(self) -> None:
        """After block learning, the device memory a network reports covers its block buffers; a Gauss-Newton call
        adds its curvature buffer, which holds at least two factors of a hidden layer of 140 neurons."""
        model = MultilayerGLE.from_widths(BATCH, WIDE_WIDTHS, seed=0, device=BLOCK_DEVICE)
        model.train_blocks(inputs_of(), targets_of(), block=STEPS, boundary="zero", optimizer="adam", eta=.01,
                           **INTEGRATION)
        first_order = model.device_metrics["allocated_bytes"]
        model.reset_state()
        model.train_blocks(inputs_of(), targets_of(), block=STEPS, **NEWTON, **INTEGRATION)
        newton = model.device_metrics["allocated_bytes"]
        self.assertGreater(first_order, 0)
        self.assertGreaterEqual(newton - first_order, 2 * 140 * 140 * 4)

    @unittest.skipUnless(BLOCK_DEVICE == "metal", "only Metal says whether its device runs the step's kernels")
    def test_a_device_that_cannot_run_the_step_leaves_it_to_the_host(self) -> None:
        """Where Metal cannot run the Gauss-Newton kernels its trainers keep no curvature, and the host takes the
        step, as it does under a damping floor too small for the device."""
        model, losses = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE), []
        self.assertTrue(model._gpu.keeps_curvature)
        model._gpu._library = LibraryWithoutStep(model._gpu._library)
        self.assertFalse(model._gpu.keeps_curvature)
        for _ in range(3):
            model.reset_state()
            losses.append(model.train_blocks(inputs_of(), targets_of(), block=STEPS, **NEWTON, **INTEGRATION))
        self.assertNotIsInstance(model._block_learner._preconditioner, _curvature.DevicePreconditioner)
        expected_losses, expected_weights, _ = trained(False, STEPS)
        self.assert_close(losses, expected_losses, 5, "losses")
        self.assert_close(parameters(model.state_dict()), expected_weights, 4, "parameters")

    def test_a_damping_floor_too_small_for_the_device_leaves_the_products_to_the_host(self) -> None:
        results = [trained(on_device, STEPS, damping_floor=0.0, damping=.01)[:2] for on_device in (True, False)]
        self.assertEqual(results[0], results[1])

    def test_each_network_of_a_population_steps_as_it_would_alone(self) -> None:
        """Narrow layers, whose products the kernels take; a wide one, whose products the matrix library takes a
        layer and a network at a time; and layers the solver inverts, a network at a time: every move and inversion
        must find each network's share of the curvature buffer. A damping of one keeps the solver's inversions the
        device's own."""
        for widths, options in ((WIDTHS, {}), (WIDE_WIDTHS, {}), (SOLVED_WIDTHS, dict(damping=1.0))):
            with self.subTest(widths=widths):
                self.check_population_steps_as_alone(widths, {**NEWTON, **INTEGRATION, **options})

    def check_population_steps_as_alone(self, widths: tuple[int, ...], options: dict[str, Any]) -> None:
        members = [MultilayerGLE.from_widths(BATCH, widths, seed=seed) for seed in range(NETWORKS)]
        population = GLEPopulation(members, device=BLOCK_DEVICE)
        alone = [MultilayerGLE.from_state_dict(member.state_dict(), device=BLOCK_DEVICE) for member in members]
        for _ in range(3):
            together = population.train_blocks([inputs_of(n, widths) for n in range(NETWORKS)],
                                               [targets_of(n, widths) for n in range(NETWORKS)], block=STEPS,
                                               **options)
            separate = [model.train_blocks(inputs_of(n, widths), targets_of(n, widths), block=STEPS, **options)
                        for n, model in enumerate(alone)]
            self.assert_close(together, separate, 5, "losses")
        self.assertIsInstance(population._block_learner._preconditioner, _curvature.DevicePreconditioner)
        for checkpoint, model in zip(population.state_dicts(), alone):
            self.assert_close(parameters(checkpoint), parameters(model.state_dict()), 4, "parameters")


if __name__ == "__main__":
    unittest.main()

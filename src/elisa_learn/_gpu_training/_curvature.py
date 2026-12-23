"""The Gauss-Newton step of block learning: each network's curvature, and the step it gives every network.

A probe is a block's exact reverse run on random unit output errors in
place of the real ones. Its gradient G for a layer, with the biases as one
more input, satisfies E[vec(G) vec(G)^T] = J^T J, the Gauss-Newton matrix
of the block's outputs in that layer's parameters. Each network keeps
running means of G G^T and G^T G, and its step for a layer is
s (L + d s/n I)^-1 G (R + d s/m I)^-1, with s the factors' common trace and
d the damping.

A backend that keeps the matrices on its device takes the products there:
the device folds each probe into the factors and steps the gradients, and
the host only inverts the damped factors when they change. For wide layers
the device's solver inverts them too.
"""
from array import array
from functools import cached_property
from warnings import warn

# The damping's range under the trust region.
_LEAST_DAMPING, _MOST_DAMPING = 1e-8, 1e4
# The moves of the device's Gauss-Newton step, as the backend's `NewtonLayout::Action` numbers them: a half fold and a
# half step take their wide layers' products with half-precision operands on CUDA and ROCm; Metal takes them as a fold
# and a step.
_HOLD, _FOLD, _STEP, _HALF_STEP, _HALF_FOLD = 0, 1, 2, 3, 4
# The fold and the step to take for each matrix precision of a span's products, as the block settings number them.
_FOLD_OF_PRECISION = {0: _FOLD, 1: _HALF_FOLD, 2: _HALF_FOLD}
_STEP_OF_PRECISION = {0: _STEP, 1: _HALF_STEP, 2: _HALF_STEP}
# The least damping floor under which the device takes the products: its factors are single precision, and a
# smaller damping would not cover their rounding.
DEVICE_DAMPING_FLOOR = 1e-3
# The most diagonal blocks a factor kept block-diagonal splits into, the backend's `NewtonBlocks::MOST`, and the
# values a layer's solver reports take, its `NewtonStatuses::A_LAYER`: four runs of one report a block.
_MOST_BLOCKS = 16
_REPORTS_A_LAYER = 4 * _MOST_BLOCKS


def diagonal_blocks(rows, block):
    """The first and last-plus-one row of each diagonal block of a factor of `rows` rows kept as blocks of about
    `block` rows, as the backend splits it: rows // block blocks, at least one and at most _MOST_BLOCKS, each of
    rows divided by the count of blocks, the last also the rows left over. Zero keeps the factor whole."""
    count = min(max(rows // block, 1), _MOST_BLOCKS) if block > 0 else 1
    each = rows // count
    return [(part * each, rows if part == count - 1 else (part + 1) * each) for part in range(count)]


def _blockwise_inverse(numpy, matrices):
    """The inverses of matrices that are block-diagonal, all of one shape, block by block: `matrices` is a pair of
    the stacked matrices and their factor's diagonal blocks."""
    stacked, blocks = matrices
    inverses = numpy.zeros_like(stacked)
    for first, last in blocks:
        inverses[:, first:last, first:last] = numpy.linalg.inv(stacked[:, first:last, first:last])
    return inverses


def _layer_matrices(shapes, values):
    """Each layer's part of every network's values, as networks by outputs by inputs and one: the weights', then
    the biases'. `values` holds one row per network."""
    import numpy
    first = 0
    for outputs, inputs in shapes:
        weights = values[:, first:first + outputs * inputs].reshape(-1, outputs, inputs)
        bias = values[:, first + outputs * inputs:first + outputs * (inputs + 1)]
        yield numpy.concatenate([weights, bias[:, :, None]], axis=2)
        first += outputs * (inputs + 1)


def _products(numpy):
    """Where matrix products are taken. Some BLAS libraries, Apple's Accelerate among them, leave
    floating-point flags raised by products of finite matrices, which NumPy would report as overflow or
    division by zero; the flags are ignored there, and a product that is not finite still shows in the
    step it gives."""
    return numpy.errstate(divide="ignore", over="ignore", invalid="ignore")


class Curvature:
    """One network's Kronecker-factored Gauss-Newton matrix for each layer, estimated from probes.

    The damping, relative to the mean curvature, never falls below
    `damping_floor`, and a layer's step whose root mean square exceeds
    `step_bound` is scaled down to it. With a positive `block`, each factor
    keeps its diagonal blocks of about that many rows alone, as
    `diagonal_blocks` splits it, and zeroes elsewhere, and the step inverts
    it block by block. The factors are inverted anew after the first probe
    and after every `invert_every`th probe from it, and after every change
    of damping; the steps between keep the inverses taken last.
    """

    def __init__(self, shapes, damping, decay, damping_floor=0.0, step_bound=None, block=0, invert_every=1):
        self.shapes, self.block, self.invert_every = shapes, block, invert_every
        self.damping_floor, self.step_bound = damping_floor, step_bound
        self.damping, self.decay, self.probes, self._damping_changes = max(damping, damping_floor), decay, 0, 0
        # The step of this network alone, for precondition().
        self._alone = None

    # Device training needs only the shape and damping metadata. Materialize
    # host matrices on the first host probe, inspection or solver fallback.
    @cached_property
    def _numpy(self):
        try:
            import numpy
        except ModuleNotFoundError as error:
            if error.name != "numpy":
                raise
            raise ModuleNotFoundError("Host curvature computation and factor inspection require NumPy",
                                      name="numpy") from error
        return numpy

    @cached_property
    def left(self):
        return [self._numpy.zeros((outputs, outputs)) for outputs, _ in self.shapes]

    @cached_property
    def right(self):
        return [self._numpy.zeros((inputs + 1, inputs + 1)) for _, inputs in self.shapes]

    @property
    def version(self):
        """Counts the changes of the factors and the damping, so that factors read from a device are kept between
        them."""
        return self.probes + self._damping_changes

    @property
    def inversions(self):
        """Counts the changes after which the factors are inverted anew: the first probe and every invert_every-th
        probe from it, and every change of damping. Inverted factors are kept between them."""
        return -(-self.probes // self.invert_every) + self._damping_changes

    def probe(self, gradient):
        """Take one probe's gradient into the factors."""
        self.probes += 1
        values = self._numpy.asarray(gradient, dtype=self._numpy.float64)[None]
        for layer, matrix in enumerate(_layer_matrices(self.shapes, values)):
            matrix = matrix[0]
            with _products(self._numpy):
                self.left[layer] = self.decay * self.left[layer] + (1 - self.decay) * self._kept(matrix @ matrix.T)
                self.right[layer] = self.decay * self.right[layer] + (1 - self.decay) * self._kept(matrix.T @ matrix)

    def _kept(self, factor):
        """What a factor keeps of a probe's product: its diagonal blocks alone where the factors are kept as such."""
        if self.block <= 0:
            return factor
        kept = self._numpy.zeros_like(factor)
        for first, last in diagonal_blocks(len(factor), self.block):
            kept[first:last, first:last] = factor[first:last, first:last]
        return kept

    def precondition(self, gradient):
        """The damped Gauss-Newton step for every parameter, in the order the gradient lists them."""
        if self._alone is None:
            self._alone = Preconditioner([self])
        return self._alone.steps([gradient])[0]

    def kept(self):
        """A step lowered its block's loss: trust the curvature more, down to the floor."""
        self._damped(max(self.damping / 2, self.damping_floor, _LEAST_DAMPING))

    def refused(self):
        """A step raised its block's loss: trust the curvature less."""
        self._damped(min(self.damping * 4, _MOST_DAMPING))

    def _damped(self, damping):
        """Take a new damping."""
        if damping != self.damping:
            self.damping = damping
            self._damping_changes += 1


class Preconditioner:
    """Every network's damped Gauss-Newton step, each layer's products taken for all networks at once.

    The networks share their layers' shapes, their step bound and how often
    their factors are inverted. The inverted factors are kept until a
    network's curvature counts an inversion more.
    """

    def __init__(self, curvatures):
        self.curvatures = curvatures
        # The curvatures' counts of inversions when their factors were last inverted.
        self._inverted_at, self._inverses = None, None
        # Every network's gradient from the last block, kept for the step.
        self._held = None

    def hold(self, gpu):
        """Keep every network's gradient from the last block for the step."""
        self._held = [gpu.gradient(network) for network in range(gpu.networks)]

    def probe(self, gpu, products=0):
        """Take every network's gradient, as a probe left it, into its curvature. The host takes the products in
        double precision whatever `products`, the precision a span's products take."""
        for network, curvature in enumerate(self.curvatures):
            curvature.probe(gpu.gradient(network))

    def step(self, gpu, products=0):
        """Replace every network's gradient on the device by the step of the gradient held. The host takes the
        products in double precision whatever `products`, the precision a span's products take."""
        for network, step in enumerate(self.steps(self._held)):
            gpu.set_gradient(step, network)

    def refresh(self, gpu):
        """Bring the curvatures' factors up to date; the host's always are."""

    def steps(self, gradients):
        """Each network's step for every parameter, in the order its gradient lists them."""
        numpy, curvature = self.curvatures[0]._numpy, self.curvatures[0]
        if self.stale:
            self._inverted_at, self._inverses = self._inversions(), self._inverted(self.curvatures)
        values = numpy.stack([numpy.asarray(gradient, dtype=numpy.float64) for gradient in gradients])
        pieces = []
        for (scale, left, right), matrices in zip(self._inverses, _layer_matrices(curvature.shapes, values)):
            with _products(numpy):
                step = self._bounded(scale * left @ matrices @ right, curvature.step_bound)
            pieces.extend((step[:, :, :-1].reshape(len(values), -1), step[:, :, -1]))
        return [array("f", row.tobytes()) for row in numpy.concatenate(pieces, axis=1).astype(numpy.float32)]

    @property
    def stale(self):
        """Whether a curvature counted an inversion since its factors were last inverted."""
        return self._inversions() != self._inverted_at

    def _inversions(self):
        """Every curvature's count of inversions."""
        return [each.inversions for each in self.curvatures]

    @staticmethod
    def _inverted(curvatures):
        """Each layer's scales, the factors' common traces, and its damped factors inverted, network by network, block
        by block where the curvatures keep the factors block-diagonal."""
        numpy, inverses = curvatures[0]._numpy, []
        corrections = numpy.array([1 - each.decay ** each.probes for each in curvatures])[:, None, None]
        dampings = numpy.array([each.damping for each in curvatures])[:, None, None]
        block = curvatures[0].block
        for layer in range(len(curvatures[0].shapes)):
            left = numpy.stack([each.left[layer] for each in curvatures]) / corrections
            right = numpy.stack([each.right[layer] for each in curvatures]) / corrections
            scale = numpy.trace(left, axis1=1, axis2=2)[:, None, None]
            damped = [factor + dampings * scale / factor.shape[1] * numpy.eye(factor.shape[1])
                      for factor in (left, right)]
            inverses.append((scale, *(_blockwise_inverse(numpy, (each, diagonal_blocks(each.shape[1], block)))
                                      for each in damped)))
        return inverses

    def _bounded(self, steps, bound):
        """Each network's step for a layer, scaled down to a root mean square of `bound` where it is larger."""
        if bound is None:
            return steps
        numpy = self.curvatures[0]._numpy
        sizes = numpy.sqrt(numpy.mean(steps * steps, axis=(1, 2), keepdims=True))
        return numpy.where(sizes > bound, steps * (bound / numpy.maximum(sizes, 1e-30)), steps)


class DevicePreconditioner(Preconditioner):
    """Every network's damped Gauss-Newton step, its products taken on the device.

    The device keeps each network's matrices a stride apart: every layer's
    two factors, then their damped inverses in the same order, then what
    the step and the device's solver work in. It folds the probes into the
    factors itself. Where a network's curvature counted an inversion since
    the last, the inverses are taken anew on the device, in single
    precision: a block of threads inverts each narrow factor and
    the device's solver each wide one. Where a damped factor proves not
    positive definite in single precision, the device inverts the network's
    factors anew with every diagonal value raised by a share of itself that
    covers the rounding over the factor's rows, and again with eight times
    that share while the solver still refuses them, a few times at most;
    where that fails too, the host reads the network's factors and writes
    their inverses instead. A network's next inversion starts at the share
    its last one needed, and one share lower where its first attempt
    sufficed. `covers` reads which share each network's last
    inversion took. The curvatures' factors are the device's as of the last
    `refresh`.
    """

    def __init__(self, curvatures):
        super().__init__(curvatures)
        shapes = curvatures[0].shapes
        self._factors = sum(outputs * outputs + (inputs + 1) * (inputs + 1) for outputs, inputs in shapes)
        # A layer's two working matrices, its step's summed squares and a trace, and the solver's reports; and the
        # network's cover, just before its reports.
        self._reports = _REPORTS_A_LAYER * len(shapes)
        self._stride = 2 * self._factors + 1 + sum(2 * (inputs + 1) * outputs + 2 + _REPORTS_A_LAYER
                                                   for outputs, inputs in shapes)
        # The curvatures' versions when their factors were last read from the device.
        self._read = [None] * len(curvatures)

    def hold(self, gpu):
        gpu.newton(_HOLD)

    def probe(self, gpu, products=0):
        for curvature in self.curvatures:
            curvature.probes += 1
        gpu.newton(_FOLD_OF_PRECISION[products], self.curvatures[0].decay, self.curvatures[0].block)

    def step(self, gpu, products=0):
        if self.stale:
            self.invert(gpu)
        gpu.newton(_STEP_OF_PRECISION[products], self.curvatures[0].step_bound or 0.0, self.curvatures[0].block)

    def drawn(self, probes, inverted):
        """Count `probes` probes that the device drew and folded on its own, and take the inverses it left after
        them as current where `inverted`, and else as stale, whatever the counts say."""
        for curvature in self.curvatures:
            curvature.probes += probes
        self._inverted_at = self._inversions() if inverted else None

    def invert(self, gpu):
        """Take every network's inverses anew, on the device and, where it refuses a network's, on the host."""
        self._invert(gpu)
        self._inverted_at = self._inversions()

    def refresh(self, gpu):
        """Take each network's factors from the device where they changed since they were last taken."""
        self._read_factors(gpu, range(len(self.curvatures)))

    def covers(self, gpu):
        """The share of itself by which every diagonal value of a damped factor of n rows was raised, times n, when
        the device last inverted each network's factors: zero where the solver took them as they were, and the last
        share tried where the host inverted them."""
        cover = array("f", [0.0])
        found = []
        for network in range(len(self.curvatures)):
            gpu.read_curvature(cover, (network + 1) * self._stride - self._reports - 1)
            found.append(float(cover[0]))
        return found

    def _invert(self, gpu):
        """Leave every network's inverted factors on the device: the device takes them, and the host those of a
        network whose damped factors the device finds not positive definite in single precision."""
        for_host = [network for network, each in enumerate(self.curvatures)
                    if not gpu.invert_curvature(network, each.damping, 1 - each.decay ** each.probes, each.block)]
        if not for_host:
            return
        if self._native_solver is not None:
            self._recover(gpu, for_host)
        else:
            self._read_factors(gpu, for_host)
            selected = [self.curvatures[network] for network in for_host]
            self._write_inverses(gpu, self._inverted(selected), for_host)

    @cached_property
    def _native_solver(self):
        try:
            from .._cpu import invert_curvature, prefer_native_curvature
        except ImportError:
            warn("Rebuild the Learn CPU extension for native curvature recovery. Using NumPy.",
                 RuntimeWarning, stacklevel=3)
            return None
        if not prefer_native_curvature(self._factor_sizes, self.curvatures[0].block):
            try:
                _ = self.curvatures[0]._numpy
            except ModuleNotFoundError as error:
                if error.name != "numpy":
                    raise
            else:
                warn("Using NumPy for wide curvature recovery without a linked native LAPACK.",
                     RuntimeWarning, stacklevel=3)
                return None
        return invert_curvature

    @cached_property
    def _factor_sizes(self):
        return array("I", (size for outputs, inputs in self.curvatures[0].shapes for size in (outputs, inputs + 1)))

    def _recover(self, gpu, networks):
        """Stage the refused inverses before writing any of them back."""
        solved = []
        for network in networks:
            curvature = self.curvatures[network]
            values = array("f", [0.0]) * self._factors
            gpu.read_curvature(values, network * self._stride)
            correction = 1 - curvature.decay ** curvature.probes
            if not self._native_solver(values, self._factor_sizes, curvature.block, curvature.damping, correction):
                raise ArithmeticError("Cannot invert the damped curvature of network %d" % network)
            solved.append((network, values))
        for network, values in solved:
            gpu.write_curvature(values, network * self._stride + self._factors)

    def _read_factors(self, gpu, networks):
        """Read only stale factors, keeping their original device indices."""
        for network in networks:
            curvature = self.curvatures[network]
            version = curvature.version
            if self._read[network] == version:
                continue
            numpy = curvature._numpy
            values, first = numpy.empty(self._factors, dtype=numpy.float32), 0
            gpu.read_curvature(values, network * self._stride)
            for layer, (outputs, inputs) in enumerate(curvature.shapes):
                for factors, size in ((curvature.left, outputs), (curvature.right, inputs + 1)):
                    factors[layer] = values[first:first + size * size].reshape(size, size).astype(numpy.float64)
                    first += size * size
            self._read[network] = version

    def _write_inverses(self, gpu, inverses, networks):
        """Give the device the inverted factors of each of `networks`, the scale within the one over a layer's
        neurons."""
        numpy = self.curvatures[0]._numpy
        for row, network in enumerate(networks):
            pieces = [piece.ravel() for scale, left, right in inverses
                      for piece in (scale[row] * left[row], right[row])]
            gpu.write_curvature(numpy.concatenate(pieces).astype(numpy.float32), network * self._stride + self._factors)


def preconditioner_for(curvatures, gpu, on_device=True):
    """The steps of networks on `gpu`: on the device, inverses included, where `on_device` allows it, the backend
    keeps the matrices there and the damping never falls under the least the device's precision covers; else on
    the host."""
    curvature = curvatures[0]
    if not (on_device and gpu.keeps_curvature and curvature.damping_floor >= gpu.least_damping_floor):
        _ = curvature._numpy  # Check the host dependency before training changes any state.
        return Preconditioner(curvatures)
    return DevicePreconditioner(curvatures)

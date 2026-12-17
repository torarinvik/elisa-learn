# How the GPU backends take the Gauss-Newton step

`train_blocks(optimizer="gauss_newton")` divides each layer's gradient by
a Kronecker-factored Gauss-Newton matrix, which random probes of the
block's reverse estimate ([Block learning](block_learning.md#gauss-newton-steps)
describes the settings). `optimizer="empirical_fisher"` takes the same
step with the empirical Fisher, whose factors fold the block's own
gradient instead of a probe's, as [below](#the-empirical-fisher) says. These notes say where each GPU backend keeps that
curvature and how it takes the step; [the backends'
notes](backends.md#block-learning) describe the block learning around it.

## Probes and the trust region

A probe reruns the reverse on random output errors over the tape already
there, drawn by each value's place on its own network's tape of rates, so
a network probes in a population as it would alone and the same way
whatever else the buffer holds. The trust region replays every network's
block at once and keeps or refuses each network's step by that network's
own loss.

## The empirical Fisher

The empirical Fisher takes the same moves as the Gauss-Newton step but
runs no probe. A block's moves start by holding its gradient: a kernel
copies it from the block buffer to the curvature buffer, where the step
reads it, and leaves the block buffer's gradient as it was. The fold then
reads the block buffer as it would after a probe, and there it finds the
block's own gradient. So a fold of the empirical Fisher is a fold of the
gradient the step divides, and the probe's pass over the block is skipped.
In a call over many sequences the schedule names the curvature, and the
device skips that pass the same way.

## Where the curvature lives

Training entirely on the device and reading the solver's cover do not
require NumPy. The Learn CPU extension also handles refused device
inversions without NumPy. Install NumPy for host training steps and
factor inspection. Without it these operations raise `ModuleNotFoundError`.
Host arrays are allocated on demand.

Every GPU backend keeps the matrices on the device, in a curvature buffer
of its own ([`src/gpu/newton/`](../src/gpu/newton)), wherever the damping
floor is at least 0.001. Under a smaller floor the single-precision factors
would not be damped beyond their rounding, so the host takes the step
instead: it reads each network's gradient out and writes its step back,
keeps the matrices in NumPy, one pair of factors per layer and network,
and takes every network's step for a layer in one batched product, with
the inverted factors kept until `invert_every` or a change of damping
calls for an inversion. A Metal
device that cannot run the step's kernels or Metal Performance Shaders
leaves the step to the host the same way.

CUDA, ROCm and Metal lay out the curvature buffer alike and run the same
kernels on it. Each network's share of the buffer holds every layer's two
factors, then their damped inverses in the same order, then what a step
works in: each layer's gradient as a matrix with the biases as one more
input, held for the step, which the step's second product replaces; and a
product matrix, which holds the gradient a fold takes and then the step's
first product. Last come the cover the network's last inversion took, as
[below](#when-a-decomposition-fails) says, and what the solver reported of
it. CUDA and ROCm queue each move of the step on the trainer's
stream; the Metal host
([`src/gpu/metal/metal_newton.elisa`](../src/gpu/metal/metal_newton.elisa))
encodes each move into one command buffer and waits for it.
`learner.curvature` reads the factors from the device when it is asked for
them.

## Folding a probe and taking a step

A kernel copies the gradients from the block buffer to those matrices.
The matrix library folds a probe's gradient into a layer's factors in two
products and takes a layer's step in two more. On Metal that library is
Metal Performance Shaders, which takes the products between compute
encoders and reads a matrix row by row, where the buffer keeps it column
by column as the CUDA and ROCm libraries read it. So Metal reads each
matrix as its transpose and takes a step's two products with their
factors swapped, which gives the same step. Where no layer has more than
128 neurons or inputs, kernels take the products instead, a thread per
value and one launch for every layer and network, since the matrix library
takes longer to be asked for so small a product than the product takes.

A kernel then sums each layer's squared step in parts of a block of
threads each, spread over the whole GPU, another adds each layer's parts
in order, and a third writes the step, bounded, back over the gradient in
the block buffer, where the block's step phase reads it. After a probe or
a change of damping the inverses are taken anew, and between those nothing
of the step crosses to the host.

## Half-precision products

With `matrix_precision="half"` or `"plain_half"`, a layer with at least
256 neurons and 256 inputs on CUDA, 512 of each on Metal and 1,024 of each
on ROCm, where narrowing costs more beside the products, takes its fold's
two products and its step's two with half-precision operands: each operand
is narrowed by a power of two of its own, as a span's are, into regions at
the start of the half buffer that the operands take in turn, and each
product sums in single precision. A fold narrows the gradient it folds
once for both of its products, which add to what each factor keeps of
itself. A step's inverted factors stay the same until the next inversion,
so the first step after an inversion narrows them into a buffer of their
own, and every step until the next one reads them there. The biases make a
layer's inputs one more than its weights' rows, so the matrices' sizes are
seldom multiples of the eight halves the matrix library's fastest products
need: the narrowings pad each matrix with zeroes to such multiples, which
leaves every product's values as they were, and a padded product writes
its result into a padded region of its own, from where a kernel copies it
into the layer's matrix.

Metal narrows the operands with the same kernels
([`src/gpu/metal/metal_newton_halves.elisa`](../src/gpu/metal/metal_newton_halves.elisa)),
but Metal Performance Shaders fixes a product's scale when the product
is encoded, before the device has found the operands' powers of two, as
it does for the spans' products. So each product sums at the share of it
that its result takes, and a dispatch then multiplies the result by the
operands' inverse powers. That dispatch would scale what a factor keeps
of itself too, so a fold always writes its products into a padded region
of its own, which the copying kernel adds to the share of the factor
that it keeps. A step's products replace what their results held, so
they go straight into the layer's matrices, padded only along the sums.
Metal narrows a network's inverted factors into their own buffer as part
of the inversion itself, right after the inverses are finished, and every
step until the next inversion reads them there.

## Inverting the factors

The device inverts the factors where they lie
([`src/gpu/newton/newton_inverse.elisa`](../src/gpu/newton/newton_inverse.elisa)):
a kernel sums the trace of each factor over a layer's neurons, and another
writes the damped factors where the inverses go. One launch then inverts
every factor of fewer than 256 rows, a block of threads each, by
Gauss-Jordan elimination, which needs no pivoting since a damped factor is
positive definite; asking the solver library for so small an inversion
takes longer than the inversion. The solver library takes each larger
factor's Cholesky decomposition and from it the inverse, and a kernel then
mirrors the inverse's lower triangle above its diagonal. On CUDA and ROCm,
layers in a row that share their sizes keep their factors equally far
apart, so such a run's factors are taken in one call.

- On CUDA the solver takes the run's decompositions in turn and then
  inverts each factor from its decomposition on its own. A decomposition or an
  inversion of one factor keeps only part of a GPU busy, so six solvers
  take the factors, each on a stream of its own: the factors over the
  layers' neurons start at the first and those over their inputs at the
  fourth, and each run's factors go round the solvers in turn. Every
  solver starts after the work queued before the inversion, and the
  trainer's stream waits for all of them before the inverses are used. A
  round of the solvers' streams has a type of its own that keeps this
  order ([`src/gpu/newton/newton_lanes.elisa`](../src/gpu/newton/newton_lanes.elisa)).
- On ROCm every call takes a whole run
  ([`src/gpu/newton/hip_inverse.elisa`](../src/gpu/newton/hip_inverse.elisa)). For
  factors of fewer than 2,048 rows there are three: the solver decomposes
  every factor into a triangle L, one triangular solve of L W = I inverts
  every triangle, and one batched product writes each inverse, W
  transposed times W, where its factor lay, which takes less time than
  the solver's own inversion of one factor after another. A larger
  factor is taken in diagonal blocks of 512 rows, the last with the rows
  left over, because the GPU takes matrix products faster than the
  solver's decomposition of a large matrix. The solver decomposes one
  diagonal block; a triangular solve gives L's columns below it; a product
  takes those columns' share off the factor to their right, which leaves
  the next block ready. W then takes a solve for each block, over L's rows
  from that block down, and the inverse a product for each block, over
  W's rows from that block down, since W holds zeros above its diagonal.
  The arithmetic is that of the whole decomposition, taken in another
  order; narrower factors stay whole because blocks save them little
  time. Each block's decomposition reports on its own, and the factor's
  report is the sum of its blocks', zero only where all succeeded.
- On Metal the solver library is the LAPACK of Apple's Accelerate
  framework, on the host's CPU
  ([`src/gpu/metal/metal_newton_lapack.elisa`](../src/gpu/metal/metal_newton_lapack.elisa)),
  which takes a Cholesky decomposition far faster than Metal Performance
  Shaders takes one on the GPU. The curvature buffer lies in memory the
  CPU and the GPU share, so nothing is copied. Once a command buffer with
  the traces, the damped copies and the narrow factors' inversion has
  completed
  ([`src/gpu/metal/metal_newton_inverse.elisa`](../src/gpu/metal/metal_newton_inverse.elisa)),
  the host takes each larger factor where it lies, one at a time: its
  Cholesky decomposition (`spotrf`) and from that its inverse (`spotri`),
  both in the factor's lower triangle. It writes a zero where the
  solver's report goes where both found the factor positive definite,
  else a one. A command buffer of its own then mirrors every inverse,
  and the host reads the reports once it has completed.

With `curvature_block` a fold takes only each factor's diagonal blocks and
the factor keeps zeroes outside them: the matrix library takes a product
for each block, writing it where the block lies within the factor, and the
kernels that fold narrow layers write the zeroes themselves. The damped
copy keeps zeroes there too, so Gauss-Jordan elimination inverts it block
by block on its own. The solver library takes each diagonal block on its
own, reading the block where it lies inside its factor, with the rows of
its whole factor; on CUDA the blocks go round the solvers in turn too.
The matrix library then takes the step as a product for each diagonal
block of an inverse, reading the gradient's rows or columns that block
covers, instead of one product of the whole inverse with its zeroes.

## When a decomposition fails

Each inversion's reports stay in the curvature buffer, a run of layers'
reports side by side, one such run for each of up to 16 diagonal blocks.
Where one says a damped factor was not positive definite in single
precision, the backend inverts that network's factors anew with every
diagonal value raised by a small share of itself, the cover: 2^-21 (about
4.8e-7) times the factor's rows. A single-precision Cholesky decomposition
fails where the factor, scaled to a unit diagonal, has an eigenvalue under
a few times its rows times the precision's rounding, which happens to wide
factors drawn from few probes; the raise lifts every eigenvalue above
that. A factor near low rank, as the empirical Fisher's often is, can come
out of its single-precision sums with eigenvalues further under zero than
that. So where the solver refuses the factors again, the backend takes
them anew with eight times the cover, and again, up to four covers in all,
the last 2^-12 times the rows; in a call over many sequences only the
networks still refused are taken anew. The host remembers each network's
cover: its next inversion starts with the cover its last one ended on, so
a network whose factors keep needing a cover does not pay for the refused
attempts below it each time, and with one cover less where that cover
sufficed at once, so that the cover falls back once the factors no longer
need it. Metal does the same; there the host's CPU decomposes the wide
factors, and refuses them as CUDA's and ROCm's solvers do. The cover each
network's last inversion took stays in the curvature buffer, zero where
none was needed. Only where every cover fails does the host read the
network's factors, invert them damped in double precision, and write the
inverses back, which takes seconds for factors of thousands of rows.

Only networks that exhausted their retries enter recovery.
[HostCurvature](../src/matrices/curvature.elisa) reads each network's
packed FP32 factors and applies bias correction and damping in FP64.
[Pivoted inversion](../src/matrices/pivoted.elisa) handles invertible
indefinite factors by exchanging rows and undoing the permutation on
the columns. On macOS blocks above 12 rows use Accelerate's `dgesv`.
The CPU and GPU share
[diagonal block boundaries](../src/matrices/newton_blocks.elisa).
The host stages all recovered FP32 inverses before uploading any of
them. A failed solve raises `ArithmeticError` and leaves the device
inverses stale. Factor inspection tracks device versions separately
for each network.

Without linked LAPACK, if any diagonal block exceeds 16 rows and NumPy
is installed, Learn warns and selects batched NumPy inversion for the
session's recovery operations. The portable Elisa solver handles all
sizes when NumPy is absent. Wide blocks can be slower in that case.

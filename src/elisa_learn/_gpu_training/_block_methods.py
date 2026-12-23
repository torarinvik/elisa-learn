"""What a network of dense layers adds for block learning on a GPU: training in blocks of steps, a forward pass in
blocks, and training on many independent sequences in one call."""

from __future__ import annotations

from typing import TYPE_CHECKING, SupportsIndex

from ._blocks import run_blocks, train_blocks
from ._examples import keep_examples, train_examples
from ._sequences import train_sequences


if TYPE_CHECKING:
    from collections.abc import Iterable

    from .._types import (Batches, BeforeStep, BlockOptimizer, Boundary, Examples, MatrixPrecision, NetworkFrames,
                          NetworkSequences, TapePrecision, Trained)
    from ._examples import DeviceExamples

else:
    Trained = object


class BlockMethods(Trained):
    """The block-learning methods of MultilayerGLE."""

    def train_blocks(self, inputs: NetworkFrames, targets: NetworkFrames, *, block: int, dt: float, tau_m: float,
                     tau_r: float, eta: float, boundary: Boundary = "calibrated", forgetting: float = 0.99,
                     whiten: float = 0.0, whiten_cut: float | None = None, whiten_band: float = 0.0,
                     weight_decay: float = 0.0, optimizer: BlockOptimizer = "sgd", momentum: float = 0.0,
                     nesterov: bool = False, betas: tuple[float, float] | None = None, epsilon: float | None = None,
                     damping: float = 0.1, curvature_decay: float = 0.95, trust: bool = False,
                     probe_seed: SupportsIndex = 0, probe_every: int = 4, damping_floor: float = 0.01,
                     step_bound: float | None = 0.005, matrix_precision: MatrixPrecision = "single",
                     tape_precision: TapePrecision = "single", curvature_block: int = 0, invert_every: int = 1,
                     first_sample: int = 0, whole_batch: int | None = None,
                     before_step: BeforeStep | None = None) -> float:
        """Train on targets with exact credit over blocks of `block` steps, on a GPU. Returns mean squared error.

        The weights stay still while a block is taped. The exact reverse of
        its steps gives every neuron its credit at every step, each
        parameter's gradient is the sum over the block's steps of its
        batch-mean gradient, and the parameters move once per block, by
        eta along that sum or as optimizer, momentum, nesterov, betas and
        epsilon say in run(). A last block may be shorter.

        boundary says what the steps after a block owe its last step:
        "zero" leaves it out, and "calibrated" takes the error neurons'
        estimate, scaled per neuron by a gain fitted to what later blocks
        found, with earlier blocks weighed down by forgetting per block.
        The gains stay with the network between calls; the first block
        after reset_state() does not fit them.

        whiten scales each frequency of a neuron's credit by one plus the
        square of the frequency times whiten times its membrane time
        constant, over one plus the square of the frequency times
        whiten_cut, without shifting it in time; whiten_cut defaults to dt.
        whiten_band then smooths the credit with that time constant.

        optimizer="gauss_newton" divides each layer's gradient by a
        Kronecker-factored Gauss-Newton matrix, estimated from one probe
        every probe_every blocks with running means that decay by
        curvature_decay, and damped by damping, relative to the mean
        curvature and never below damping_floor. With trust, each block is
        replayed and its step kept only where it lowers the block's loss;
        the damping halves after a kept step, down to damping_floor, and
        quadruples after a refused one. Without trust the damping stays as
        it starts. Where the root mean square of a layer's step, before
        eta, exceeds step_bound, the step is scaled down to it, so that eta
        times step_bound is the most a layer moves per block; None leaves
        the step unbounded. The layers must have no backward weights. curvature_block keeps
        each Kronecker factor as its diagonal blocks of about the chosen
        number of rows, at most sixteen blocks
        a factor, inverted one by one; a wide layer's inversion then takes
        time in proportion to its width times the block's rows squared, not
        its width cubed. Zero, the default, keeps every factor whole. The
        damped factors are inverted after the first probe and after every
        invert_every-th probe from it, counted across calls, and after every
        change of damping; the steps between reuse the inverses taken last.
        One, the default, inverts after every probe. The curvature's
        settings are those of the first Gauss-Newton call.

        optimizer="empirical_fisher" takes the same step with the same
        settings, but its curvature is the empirical Fisher: each layer's
        factors fold the outer products of the block's own training
        gradient, every probe_every blocks, in place of a probe's. No probe
        runs, so its blocks skip the probe's pass and probe_seed does
        nothing.

        matrix_precision="half" lets the matrix products of blocks that run
        as spans on CUDA, ROCm and Metal read their operands rounded to half
        precision and sum their terms in single precision, so that the
        matrix library may take them on a GPU's half-precision matrix units.
        Each operand is first scaled by a power of two that brings its
        largest value near the top of half precision's range, so small
        credits keep their digits. The forward pass's products also add
        back what rounding each layer's inputs left out, so the inputs reach
        every layer as closely as single precision keeps them.
        matrix_precision="plain_half" leaves that out and reads every
        operand rounded alone, as PyTorch's automatic mixed precision does,
        so its forward products take half as long. The tapes, the scans
        along time and the step stay in single precision. "single" keeps
        every product in single precision. The passes of blocks that run as
        wavefronts or a layer at a time take no matrix products, so the
        precision leaves those passes as they are; with
        optimizer="gauss_newton" or "empirical_fisher" on CUDA and ROCm, the
        products that fold a gradient into a wide layer's factors and those
        of its step read
        half-precision operands whatever the passes. Metal has no
        half-precision fold or step yet and keeps those in single precision.

        tape_precision="half" keeps the rates that blocks running as spans
        tape, which the reverse and the gradient read back, rounded to half
        precision, in half the device memory: two bytes a rate for every
        step, sample and neuron of a block. It needs CUDA or ROCm, blocks of
        at least 64 steps, which run as spans, and matrix_precision "half"
        or "plain_half", whose products read the rates as halves anyway;
        elsewhere it raises ValueError. The scans still take each neuron in
        single precision, and the credits stay in single precision. "single"
        keeps every rate in single precision.

        before_step, a function, is called with a BlockPause after each
        block's gradient is summed on the device and before the step moves
        the parameters; with curvature steps, also after each replay of the
        trust region, and with the Gauss-Newton matrix after each probe.
        The empirical Fisher folds the gradient the first pause saw. It may
        read and replace the gradient, what the calibrated boundary keeps,
        and the block's losses, so that processes that each train on part
        of a batch can add their gradients before any of them steps.

        first_sample and whole_batch say that this batch is the samples from
        first_sample on of a larger batch of whole_batch samples, split
        among several calls; Gauss-Newton's probes then draw for each sample
        the noise it would draw in the whole batch.
        """
        return train_blocks(self, inputs, targets, block=block,  # type: ignore[return-value]  # one network has one loss
                            dt=dt, tau_m=tau_m, tau_r=tau_r, eta=eta,
                            boundary=boundary, forgetting=forgetting, whiten=whiten, whiten_cut=whiten_cut,
                            whiten_band=whiten_band, weight_decay=weight_decay, optimizer=optimizer,
                            momentum=momentum, nesterov=nesterov, betas=betas, epsilon=epsilon, damping=damping,
                            curvature_decay=curvature_decay, trust=trust, probe_seed=probe_seed,
                            probe_every=probe_every, damping_floor=damping_floor, step_bound=step_bound,
                            matrix_precision=matrix_precision, tape_precision=tape_precision,
                            curvature_block=curvature_block, invert_every=invert_every, first_sample=first_sample,
                            whole_batch=whole_batch, before_step=before_step)

    def run_blocks(self, inputs: NetworkFrames, *, block: int, dt: float, tau_m: float, tau_r: float,
                   record_layer: SupportsIndex = -1, matrix_precision: MatrixPrecision = "single") -> memoryview[float]:
        """Advance over inputs in blocks of `block` steps, on a GPU, and return a layer's rates.

        Nothing is taught and no weight moves: each block is the forward
        pass train_blocks() tapes, so on a backend that takes a block's
        layers as spans, scoring a long sequence costs a few launches per
        layer. Returns a read-only FP32 snapshot of the rates of the layer
        record_layer selects, the last by default, with shape (steps,
        batch, selected width). The network's state moves on over the
        sequence as in run(); reset_state() starts the next one afresh.
        matrix_precision is as in train_blocks().
        """
        return run_blocks(self, inputs, block=block, dt=dt, tau_m=tau_m, tau_r=tau_r, record_layer=record_layer,
                          matrix_precision=matrix_precision)

    def train_sequences(self, inputs: NetworkSequences, targets: NetworkSequences, *, dt: float, tau_m: float,
                        tau_r: float, eta: float | Iterable[float], whiten: float = 0.0,
                        whiten_cut: float | None = None, whiten_band: float = 0.0, weight_decay: float = 0.0,
                        optimizer: BlockOptimizer = "sgd", momentum: float = 0.0, nesterov: bool = False,
                        betas: tuple[float, float] | None = None, epsilon: float | None = None, damping: float = 0.1,
                        curvature_decay: float = 0.95, probe_seed: SupportsIndex = 0, probe_every: int = 4,
                        damping_floor: float = 0.01, step_bound: float | None = 0.005,
                        matrix_precision: MatrixPrecision = "single", tape_precision: TapePrecision = "single",
                        curvature_block: int = 0, invert_every: int = 1) -> tuple[float, ...]:
        """Train on many independent sequences in one call, on a GPU. Returns each sequence's mean squared error.

        inputs and targets hold the sequences one after another, with
        shapes (sequences, steps, batch, inputs) and (sequences, steps,
        batch, outputs). Each sequence is what one reset_state() and one
        train_blocks() call with block=steps and boundary="zero" would take:
        a fresh state, the exact reverse of its steps, and one update. On
        CUDA, ROCm and Metal the device runs every sequence in one call, so
        the host's share of the work does not grow with the sequences; for
        Gauss-Newton steps whose products the host takes, each sequence is a
        call of its own, which ends the same way.

        eta is the learning rate of every sequence, or a sequence of one
        rate per sequence, such as a schedule over them. The other settings
        are those of train_blocks(), whose trust region this call leaves
        out. The network's state after the call is that of the last
        sequence.
        """
        return train_sequences(self, inputs, targets,  # type: ignore  # one network has its own sequences and one loss for each
                               dt=dt, tau_m=tau_m, tau_r=tau_r, eta=eta, whiten=whiten,
                               whiten_cut=whiten_cut, whiten_band=whiten_band, weight_decay=weight_decay,
                               optimizer=optimizer, momentum=momentum, nesterov=nesterov, betas=betas, epsilon=epsilon,
                               damping=damping, curvature_decay=curvature_decay, probe_seed=probe_seed,
                               probe_every=probe_every, damping_floor=damping_floor, step_bound=step_bound,
                               matrix_precision=matrix_precision, tape_precision=tape_precision,
                               curvature_block=curvature_block, invert_every=invert_every)

    def keep_examples(self, inputs: Examples, targets: Examples) -> DeviceExamples:
        """Examples copied to the GPU once, as DeviceExamples for train_examples().

        An example is one sample's sequence. inputs and targets have shapes
        (examples, steps, inputs) and (examples, steps, outputs): every
        example's frames and targets at every step, such as a dataset's
        training set. On CUDA, ROCm and Metal they are copied to the device
        here and never again; any network of this one's widths on the same
        device trains on them.
        """
        return keep_examples(self, inputs, targets)

    def train_examples(self, examples: DeviceExamples, batches: Batches, *, dt: float, tau_m: float, tau_r: float,
                       eta: float | Iterable[float], whiten: float = 0.0, whiten_cut: float | None = None,
                       whiten_band: float = 0.0, weight_decay: float = 0.0, optimizer: BlockOptimizer = "sgd",
                       momentum: float = 0.0, nesterov: bool = False, betas: tuple[float, float] | None = None,
                       epsilon: float | None = None, damping: float = 0.1, curvature_decay: float = 0.95,
                       probe_seed: SupportsIndex = 0, probe_every: int = 4, damping_floor: float = 0.01,
                       step_bound: float | None = 0.005, matrix_precision: MatrixPrecision = "single",
                       tape_precision: TapePrecision = "single", curvature_block: int = 0,
                       invert_every: int = 1) -> tuple[float, ...]:
        """Train on sequences of kept examples in one call, as train_sequences() does. Returns each sequence's mean
        squared error.

        examples are the DeviceExamples keep_examples() returns. batches has
        shape (sequences, batch) and lists, sequence by sequence, the
        number of the example each sample of the sequence's batch is. The
        call is train_sequences() on those sequences, step for step and
        value for value, but on CUDA, ROCm and Metal the device gathers them
        from the kept examples, so the host sends it only the numbers. The other
        settings are those of train_sequences().
        """
        return train_examples(self, examples, batches,  # type: ignore[return-value]  # one network has one loss for each
                              dt=dt, tau_m=tau_m, tau_r=tau_r, eta=eta, whiten=whiten,
                              whiten_cut=whiten_cut, whiten_band=whiten_band, weight_decay=weight_decay,
                              optimizer=optimizer, momentum=momentum, nesterov=nesterov, betas=betas, epsilon=epsilon,
                              damping=damping, curvature_decay=curvature_decay, probe_seed=probe_seed,
                              probe_every=probe_every, damping_floor=damping_floor, step_bound=step_bound,
                              matrix_precision=matrix_precision, tape_precision=tape_precision,
                              curvature_block=curvature_block, invert_every=invert_every)

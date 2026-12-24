"""Block learning: exact credit over blocks of steps, on a GPU.

The weights stay still while a block of steps is taped. The exact reverse
of those steps then gives every neuron its credit at every step, and the
weights move once per block. What later blocks owe the block's last step
is left out, or estimated by the layers' error neurons with a gain per
neuron that later blocks fit.
"""

from __future__ import annotations

from array import array
from operator import index
from typing import TYPE_CHECKING, SupportsIndex

from .._arguments import _finite_fp32, _step_parameters, _weight_keep
from .._descent import _descent, _wanted_moments
from .._layers import _sequence_buffer
from ._curvature import Curvature, preconditioner_for
from ._trainer import BlockPlan
from ._live_blocks import LearnerCounts, Lessons, follow, watched
from ._pause import paused

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from typing_extensions import Unpack

    from .._library_binding import Cancellation
    from .._population import GLEPopulation
    from .._types import (BeforeStep, BlockOptimizer, BlockSettings, Boundary, CurvatureSettings, DescentRule, Floats,
                          Losses, MatrixPrecision, NetworkFrames, PlanSettings, PopulationFrames, StepBounds,
                          TapePrecision, Trained, Widths)
    from ._curvature import Preconditioner
    from ._gpu import GPUTraining

    # The frames and the targets of a block, its batch and steps, and the numbers that every step takes.
    Chunk = tuple[Floats, Floats, int, int, Sequence[float]]

# The phases a block may run, as the backend numbers them.
_TAPE, _REVERSE, _CALIBRATE, _WHITEN, _GRADIENT, _STEP = 1, 2, 4, 8, 16, 32
_MASKED_TARGETS = 2
_BOUNDARIES = {"zero": 0, "calibrated": 1}
# How a span's matrix products take their terms, as the backend numbers the choices.
_MATRIX_PRECISIONS = {"single": 0, "half": 1, "plain_half": 2}
# How a span's tape keeps its rates, as the backend's `ScanGroups::Rates` numbers the choices.
_TAPE_PRECISIONS = {"single": 0, "half": 1}
# The fewest steps of a block that the GPU hosts run as a span, as the backend's `FastestSpan::STEPS` sets it.
_SHORTEST_SPAN = 64
# The optimizers that divide each layer's gradient by a Kronecker-factored curvature, numbered by where the factors
# come from as the backend's `Sequences::Curvature` numbers it: probes, the block's reverse rerun on random output
# errors, which estimate the Gauss-Newton matrix; or the training gradient itself, whose outer products make the
# empirical Fisher.
_CURVATURES = {"gauss_newton": 0, "empirical_fisher": 1}
_COUNTER_RANGE = 2**32
# A recorded layer past every network's last: the block kernels record nothing.
_NOTHING_RECORDED = 2**32 - 1


def _settings(block: int, boundary: Boundary, forgetting: float, whiten: float, whiten_cut: float | None,
              whiten_band: float, dt: float, matrix_precision: MatrixPrecision, samples: tuple[int, int] = (0, 0),
              rates: int = _TAPE_PRECISIONS["single"]) -> PlanSettings:
    """What every block of a call shares, checked: its length, boundary, whitening and matrix precision, where its
    samples start in the whole batch the probes number, with that batch's size, zero for the call's own, and how a
    span's tape keeps its rates, as `_tape_precision` numbers it."""
    if type(block) is not int or block < 1:
        raise ValueError("block expects a positive number of steps")
    if boundary not in _BOUNDARIES:
        raise ValueError(f"unknown boundary {boundary!r}; choose zero or calibrated")
    if matrix_precision not in _MATRIX_PRECISIONS:
        raise ValueError(f"unknown matrix_precision {matrix_precision!r}; choose single, half or plain_half")
    numbers = {"forgetting": forgetting, "whiten": whiten, "whiten_band": whiten_band,
               "whiten_cut": dt if whiten_cut is None else whiten_cut}
    numbers = {name: _finite_fp32(value, name) for name, value in numbers.items()}
    if not 0 <= numbers["forgetting"] <= 1:
        raise ValueError("forgetting must lie between zero and one")
    if min(numbers["whiten"], numbers["whiten_band"]) < 0 or numbers["whiten_cut"] <= 0:
        raise ValueError("whiten and whiten_band must not be negative, and whiten_cut must be positive")
    return {"length": block, "boundary": _BOUNDARIES[boundary], "forgetting": numbers["forgetting"],
            "strength": numbers["whiten"], "cut": numbers["whiten_cut"], "band": numbers["whiten_band"],
            "products": _MATRIX_PRECISIONS[matrix_precision], "first_sample": samples[0], "whole_batch": samples[1],
            "rates": rates}


def _tape_precision(tape_precision: TapePrecision, matrix_precision: MatrixPrecision, block: int,
                    gpu: GPUTraining) -> int:
    """How a span's tape keeps its rates, as the backend numbers the choice, checked. Rates kept as halves need
    blocks that run as spans, on CUDA or ROCm, whose products read half-precision operands."""
    if tape_precision not in _TAPE_PRECISIONS:
        raise ValueError(f"unknown tape_precision {tape_precision!r}; choose single or half")
    if tape_precision == "half":
        missing = [need for need, met in (
            ("a CUDA or ROCm device, since Metal keeps its rates in single precision", gpu.keeps_half_rates),
            ('matrix_precision="half" or "plain_half"', matrix_precision in ("half", "plain_half")),
            (f"blocks of at least {_SHORTEST_SPAN} steps, which run as spans", block >= _SHORTEST_SPAN)) if not met]
        if missing:
            raise ValueError('tape_precision="half" keeps the rates of blocks that run as spans in half precision, '
                             "so it needs " + "; ".join(missing))
    return _TAPE_PRECISIONS[tape_precision]


def _samples(first_sample: int, whole_batch: int | None, batch: int) -> tuple[int, int]:
    """Where a call's `batch` samples start in the whole batch its probes number, and that batch's size, checked;
    zero for the size where the call's batch is the whole one."""
    if whole_batch is None:
        if first_sample != 0:
            raise ValueError("first_sample places the batch in a whole batch, so it needs whole_batch")
        return 0, 0
    if type(first_sample) is not int or type(whole_batch) is not int:
        raise TypeError("first_sample and whole_batch expect whole numbers")
    if not 0 <= first_sample <= whole_batch - batch:
        raise ValueError(f"a batch of {batch} samples from first_sample={first_sample} on must lie inside "
                         f"whole_batch={whole_batch}")
    if whole_batch >= _COUNTER_RANGE // batch:
        raise ValueError("whole_batch is too large for the probes' 32-bit noise counters")
    return first_sample, whole_batch


def _curvature_block(curvature_block: int) -> int:
    """The rows of each diagonal block of a Kronecker factor kept block-diagonal, checked; zero keeps factors
    whole."""
    if isinstance(curvature_block, bool) or not isinstance(curvature_block, int) or not 0 <= curvature_block < 2**31:
        raise ValueError("curvature_block must be a whole number of rows from 0 up, zero for whole factors")
    return curvature_block


def _bounds(damping_floor: float, step_bound: float | None) -> StepBounds:
    """The Gauss-Newton step's damping floor and step bound, checked."""
    floor = _finite_fp32(damping_floor, "damping_floor")
    if floor < 0:
        raise ValueError("damping_floor must not be negative")
    if step_bound is not None and _finite_fp32(step_bound, "step_bound") <= 0:
        raise ValueError("step_bound must be positive, or None for no bound")
    return {"damping_floor": floor, "step_bound": step_bound}


def _inversion_interval(invert_every: int) -> int:
    """How many probes apart the Gauss-Newton factors are inverted, checked."""
    if type(invert_every) is not int or not 1 <= invert_every < 2**32:
        raise ValueError("invert_every expects a positive number of probes")
    return invert_every


def _probe_interval(probe_every: int) -> int:
    """How many blocks apart the Gauss-Newton probes lie, checked."""
    if type(probe_every) is not int or probe_every < 1:
        raise ValueError("probe_every expects a positive number of blocks")
    return probe_every


# How block passes run, as the backend numbers the choices: as it finds fastest, a layer at a time, as spans where
# it has them, or as wavefronts where the network fits them; tests set it to compare them.
_FASTEST_PASSES, _LAYER_PASSES, _SPAN_PASSES, _WAVEFRONT_PASSES = 0, 1, 2, 3
_PASSES = _FASTEST_PASSES
# Where half-precision spans keep the halves of each layer's inputs, as the backend numbers the choices: as it finds
# fastest (each layer's own where the device has room), each layer's own, or one region every layer shares; tests set
# it to check both.
_FASTEST_INPUT_HALVES, _KEPT_INPUT_HALVES, _SHARED_INPUT_HALVES = 0, 1, 2
_INPUT_HALVES = _FASTEST_INPUT_HALVES
# Whether the Gauss-Newton step's products are taken on the device where the backend keeps its matrices there;
# tests clear it to compare the device's products with the host's.
_DEVICE_STEP = True


def _plan(settings: PlanSettings, phases: int, continues: bool, probing: int = 0, seed: int = 0, *,
          supervised: int = 1) -> BlockPlan:
    """A plan for training blocks: the targets are the signals, nothing is recorded, and the hidden layers'
    error neurons hear from above where the calibrated boundary reads them."""
    return BlockPlan(phases=phases, continues=int(continues), probing=probing, seed=seed % _COUNTER_RANGE,
                     feeds_back=int(settings["boundary"] == _BOUNDARIES["calibrated"]), supervised=supervised,
                     record_layer=_NOTHING_RECORDED, passes=_PASSES, input_halves=_INPUT_HALVES, **settings)


def _credit_phases(settings: PlanSettings) -> int:
    """The phases that leave a block's gradient: tape, reverse, fit the gains, whiten, sum."""
    calibrate = _CALIBRATE if settings["boundary"] else 0
    whiten = _WHITEN if settings["strength"] or settings["band"] else 0
    return _TAPE | _REVERSE | calibrate | whiten | _GRADIENT


class BlockLearner:
    """Runs a network's chunks, or a population's, block by block on its GPU."""

    def __init__(self, model: Trained) -> None:
        self._model = model
        # Whether the next chunk follows the last block in time, so that its first block may fit the gains.
        self.continues = False
        # Each network's Gauss-Newton curvature, from its first Gauss-Newton step on, and their steps.
        self.curvatures: list[Curvature] | None = None
        self._preconditioner: Preconditioner | None = None
        # Curvature blocks run, and folds into the factors taken.
        self._blocks = self._probes = 0
        self.accepted = self.rejected = 0

    @property
    def _gpu(self) -> GPUTraining:
        """The trainer that holds the model, which is on a GPU whenever it learns in blocks."""
        gpu = self._model._gpu
        assert gpu is not None
        return gpu

    def train(self, frames: Floats, targets: Floats, batch: int, steps: int, integration: Sequence[float],
              settings: PlanSettings, descents: Callable[[int], DescentRule], before_step: BeforeStep | None = None, *,
              supervised: int = 1) -> Losses:
        """Every block tapes, reverses and steps. Returns each network's mean squared failure.

        `descents(block)` gives the descent settings of the call's block
        `block`. Without `before_step` every block goes to the device in one
        submission. With it, each block's gradient waits on the device while
        `before_step` sees the block paused, and the step follows.
        """
        gpu = self._gpu
        if before_step is not None:
            return self._train_paused(frames, targets, batch, steps, integration, settings, descents, before_step)
        plan = _plan(settings, _credit_phases(settings) | _STEP, self.continues, supervised=supervised)
        loss = gpu.run_blocks(frames, targets, batch, steps, integration, plan, descents(0))
        self.continues = True
        return loss

    def _train_paused(self, frames: Floats, targets: Floats, batch: int, steps: int, integration: Sequence[float],
                      settings: PlanSettings, descents: Callable[[int], DescentRule],
                      before_step: BeforeStep) -> Losses:
        """`train`, a block at a time, with `before_step` seeing each block between its gradient and its step."""
        gpu, length = self._gpu, settings["length"]
        totals = [0.0] * gpu.networks
        for number, first in enumerate(range(0, steps, length)):
            count = min(length, steps - first)
            chunk = _chunk_block(self._model, frames, targets, batch, steps, first, count, integration)
            losses = gpu.run_blocks(*chunk, _plan(settings, _credit_phases(settings), self.continues))
            self.continues = True
            losses = paused(before_step, gpu, "gradient", number, count, batch, _per_network(losses))
            gpu.run_blocks(*chunk, _plan(settings, _STEP, True), descents(number))
            totals = [total + count * loss for total, loss in zip(totals, losses)]
        return _chunk_losses(totals, steps, gpu.networks)

    @property
    def curvature(self) -> Curvature | None:
        """The first network's curvature, once a Gauss-Newton step has estimated it."""
        if self.curvatures is None or self._preconditioner is None:
            return None
        self._preconditioner.refresh(self._gpu)
        return self.curvatures[0]

    def train_gauss_newton(self, frames: Floats, targets: Floats, batch: int, steps: int, integration: Sequence[float],
                           settings: PlanSettings, newton: CurvatureSettings) -> Losses:
        """A damped curvature step per block and network, Gauss-Newton or empirical Fisher, kept only where it lowers
        that network's block loss.

        `frames` and `targets` hold every network's chunk, network by network. Returns each network's
        mean squared failure before its blocks' steps.
        """
        take = self._follow if self._goes_on_in_one_call(settings, newton) else self._newton_one_by_one
        return take(self._gpu, frames, targets, batch, steps, integration, settings, newton)

    def _newton_one_by_one(self, gpu: GPUTraining, frames: Floats, targets: Floats, batch: int, steps: int,
                           integration: Sequence[float], settings: PlanSettings, newton: CurvatureSettings) -> Losses:
        """`train_gauss_newton` a device call at a time, for blocks that pause."""
        length = settings["length"]
        totals = [0.0] * gpu.networks
        for number, first in enumerate(range(0, steps, length)):
            count = min(length, steps - first)
            chunk = _chunk_block(self._model, frames, targets, batch, steps, first, count, integration)
            for network, loss in enumerate(self._gauss_newton_block(gpu, chunk, settings, newton, number)):
                totals[network] += count * loss
        return _chunk_losses(totals, steps, gpu.networks)

    def _goes_on_in_one_call(self, settings: PlanSettings, newton: CurvatureSettings) -> bool:
        """Whether the library takes the call's blocks: nothing looks at them on the way, no earlier pause cut a
        probe off before the curvature took it, and the library has the settings: its counts are of 32 bits, its
        decays shares below one and its dampings numbers. A processor's trainer is no backend that the library
        could open."""
        first = self.preconditioner(newton).curvatures[0]
        held = max(settings["length"], newton["probe_every"]) < _COUNTER_RANGE and 0 <= first.decay < 1
        return (held and self._gpu.is_a_backend and first.damping == first.damping and first.probes == self._probes
                and newton.get("before_step") is None)

    def _follow(self, gpu: GPUTraining, frames: Floats, targets: Floats, batch: int, steps: int,
                integration: Sequence[float], settings: PlanSettings, newton: CurvatureSettings) -> Losses:
        """`train_gauss_newton` in one call of the library, block after block."""
        losses = self._followed(gpu, frames, targets, batch, steps, integration, settings, newton)
        return tuple(losses) if gpu.networks > 1 else losses[0]

    def follow_sequences(self, frames: Floats, targets: Floats, batch: int, steps: int, integration: Sequence[float],
                         settings: PlanSettings, newton: CurvatureSettings, rates: array[float]) -> array[float] | None:
        """Take sequences of one block each, every one from rest and at a rate of its own, in one call of the library.

        Returns every network's loss on the first sequence, then on the second, or None where a call each is needed.
        """
        if not self._goes_on_in_one_call(settings, newton):
            return None
        return self._followed(self._gpu, frames, targets, batch, steps, integration, settings, newton, rates)

    def _followed(self, gpu: GPUTraining, frames: Floats, targets: Floats, batch: int, steps: int,
                  integration: Sequence[float], settings: PlanSettings, newton: CurvatureSettings,
                  rates: array[float] | None = None) -> array[float]:
        preconditioner = self.preconditioner(newton)
        lessons = Lessons(frames, targets, batch, _layer_shapes(self._model))

        def taken(cancelled: Cancellation | None) -> array[float] | None:
            counts = LearnerCounts(self._blocks, self._probes, self.accepted, self.rejected, self.continues)
            found, losses = follow(gpu, lessons, integration, _plan(settings, 0, False), newton, preconditioner,
                                   counts, cancelled, rates)
            self._blocks, self._probes, self.accepted, self.rejected, self.continues = found
            return losses()

        return watched(gpu, steps, steps <= settings["length"], taken)  # type: ignore[return-value]  # Ctrl-C alone gives None

    def preconditioner(self, newton: CurvatureSettings, trainer: GPUTraining | None = None) -> Preconditioner:
        """The networks' Gauss-Newton steps, with each network's curvature made at the first Gauss-Newton step.
        `trainer` holds the networks where the model itself has no device."""
        if self.curvatures is None or self._preconditioner is None:
            gpu = self._gpu if trainer is None else trainer
            curvatures = [Curvature(newton["shapes"], newton["damping"], newton["curvature_decay"],
                                    newton["damping_floor"], newton["step_bound"], newton["curvature_block"],
                                    newton["invert_every"])
                          for _ in range(gpu.networks)]
            self._preconditioner = preconditioner_for(curvatures, gpu, _DEVICE_STEP)
            self.curvatures = curvatures
        return self._preconditioner

    @property
    def newton_counts(self) -> tuple[int, int]:
        """How many curvature blocks have run, and how many folds into the factors they took."""
        return self._blocks, self._probes

    def counted(self, blocks: int, probes: int) -> None:
        """Count `blocks` curvature blocks and `probes` folds that the device took on its own."""
        self._blocks += blocks
        self._probes += probes

    def _gauss_newton_block(self, gpu: GPUTraining, chunk: Chunk, settings: PlanSettings, newton: CurvatureSettings,
                            number: int) -> list[float]:
        """Block `number` of the call, for every network: its gradient, a fold into the factors every `probe_every`
        blocks, a step, and the trust region's verdict per network. Only the trust region needs the state copies.
        `newton`'s `before_step`, where there is one, sees the block after its gradient, its probe where the
        Gauss-Newton matrix draws one, and its replay."""
        trusting, pause, preconditioner = newton["trust"], newton.get("before_step"), self.preconditioner(newton)
        start = gpu.raw_state() if trusting else None
        before = _per_network(gpu.run_blocks(*chunk, _plan(settings, _credit_phases(settings), self.continues)))
        self.continues = True
        before = paused(pause, gpu, "gradient", number, chunk[3], chunk[2], before)
        preconditioner.hold(gpu)
        if self._blocks % newton["probe_every"] == 0:
            self._fold(gpu, chunk, settings, newton, lambda: paused(pause, gpu, "probe", number, chunk[3], chunk[2],
                                                                    before))
        self._blocks += 1
        kept = gpu.raw_state() if trusting else None
        preconditioner.step(gpu, settings["products"])
        gpu.run_blocks(*chunk, _plan(settings, _STEP, True))
        if start is None or kept is None:
            return before
        ended = gpu.raw_state()
        gpu.set_raw_state(gpu.with_trajectory_of(ended, start))
        after = _per_network(gpu.run_blocks(*chunk, _plan(settings, _TAPE, True)))
        after = paused(pause, gpu, "replay", number, chunk[3], chunk[2], after)
        moved = gpu.with_trajectory_of(ended, kept)
        gpu.set_raw_state(self._judged(preconditioner.curvatures, moved, kept, before, after))
        return before

    def _fold(self, gpu: GPUTraining, chunk: Chunk, settings: PlanSettings, newton: CurvatureSettings,
              seen: Callable[[], object]) -> None:
        """Take each network's gradient into its curvature: for the Gauss-Newton matrix, a probe's, the block's
        reverse rerun on random output errors, which `seen` sees first; for the empirical Fisher, the block's own,
        still on the device, which the block's pause after its gradient has seen."""
        self._probes += 1
        if newton["curvature"] == "gauss_newton":
            gpu.run_blocks(*chunk, _plan(settings, _REVERSE | _GRADIENT, True, probing=1,
                                         seed=newton["seed"] + self._probes))
            seen()
        self.preconditioner(newton).probe(gpu, settings["products"])

    def _judged(self, curvatures: Sequence[Curvature], moved: array[float], kept: array[float], before: Sequence[float],
                after: Sequence[float]) -> array[float]:
        """The state each network keeps: moved where its step lowered its block's loss, else as it was."""
        chosen, size = array("f", kept), len(kept) // len(before)
        for network, curvature in enumerate(curvatures):
            if after[network] < before[network]:
                self.accepted += 1
                curvature.kept()
                chosen[network * size:(network + 1) * size] = moved[network * size:(network + 1) * size]
            else:
                self.rejected += 1
                curvature.refused()
        return chosen


def _layer_shapes(owner: Trained) -> list[Widths]:
    """Each layer's outputs and inputs, of a network or of each network of a population."""
    shape = getattr(owner, "_shape", None)
    if shape is not None:
        return [(outputs, inputs) for _, inputs, outputs in shape]
    return [(layer.outputs, layer.inputs) for layer in owner._layers]


def _per_network(loss: Losses) -> list[float]:
    """A block's losses as a list with one per network, whether the GPU gave one float or a tuple."""
    return list(loss) if isinstance(loss, tuple) else [loss]


def _chunk_losses(totals: Sequence[float], steps: int, networks: int) -> Losses:
    """Each network's mean squared failure over a chunk of `steps` steps, from its blocks' losses summed by their
    steps: a tuple for a population, one float for a network."""
    losses = tuple(total / steps for total in totals)
    return losses if networks > 1 else losses[0]


def _chunk_block(owner: Trained, frames: Floats, targets: Floats, batch: int, steps: int, first: int, count: int,
                 integration: Sequence[float]) -> Chunk:
    """What `run_blocks` takes for steps `first` to `first + count` of every network's chunk of `steps` steps."""
    shapes = _layer_shapes(owner)
    widths = batch * shapes[0][1], batch * shapes[-1][0]
    return (_block_of(frames, widths[0], steps, first, count), _block_of(targets, widths[1], steps, first, count),
            batch, count, integration)


def _block_of(values: Floats, width: int, steps: int, first: int, count: int) -> Floats:
    """Steps `first` to `first + count` of every network's chunk of `steps` steps of `width` values each: for one
    network a view of `values`, without a copy."""
    networks = len(values) // (steps * width)
    if networks == 1:
        block = memoryview(values)[first * width:(first + count) * width]
        return values if count == steps else block  # type: ignore[return-value]  # its values are FP32
    view, block = memoryview(values), array("f")
    for network in range(networks):
        start = (network * steps + first) * width
        block.frombytes(view[start:start + count * width].cast("B"))
    return block


def train_blocks(model: Trained, inputs: NetworkFrames, targets: NetworkFrames,
                 **options: Unpack[BlockSettings]) -> Losses:
    """What `MultilayerGLE.train_blocks` does, for the model it is called on."""
    first, last = model._layers[0], model._layers[-1]
    frames = _sequence_buffer(inputs, first.batch, first.inputs, "inputs", borrow=True)
    wanted = _sequence_buffer(targets, first.batch, last.outputs, "targets", borrow=True)
    steps = len(frames) // (first.batch * first.inputs)
    if steps == 0 or len(wanted) != steps * first.batch * last.outputs:
        raise ValueError("inputs and targets must contain the same number of frames, and at least one")
    return _train(model, frames, wanted, first.batch, steps, **options)


def run_blocks(model: Trained, inputs: NetworkFrames, *, block: int, dt: float, tau_m: float, tau_r: float,
               record_layer: SupportsIndex, matrix_precision: MatrixPrecision) -> memoryview[float]:
    """What `MultilayerGLE.run_blocks` does, for the model it is called on."""
    gpu, first, last = model._gpu, model._layers[0], model._layers[-1]
    if gpu is None or not gpu.learns_blocks:
        raise RuntimeError("block passes run on a GPU backend that has the block kernels")
    recorded = _recorded_layer(len(model._layers), record_layer)
    frames = _sequence_buffer(inputs, first.batch, first.inputs, "inputs", borrow=True)
    steps = len(frames) // (first.batch * first.inputs)
    if steps == 0:
        raise ValueError("inputs must contain at least one frame")
    _, *integration = _step_parameters(1, dt, tau_m, tau_r, 0.0)
    settings = _settings(block, "zero", 1.0, 0.0, None, 0.0, integration[0], matrix_precision)
    width = model._layers[recorded].outputs
    trajectory = array("f", bytes(4 * steps * first.batch * width))
    silence = array("f", bytes(4 * steps * first.batch * last.outputs))
    # Nothing is taught: the signals are silent, no phase follows the tapes, and no weight decays.
    plan = BlockPlan(phases=_TAPE, continues=0, probing=0, seed=0, feeds_back=0, supervised=0, record_layer=recorded,
                     passes=_PASSES, input_halves=_INPUT_HALVES, **settings)
    gpu.run_blocks(frames, silence, first.batch, steps, (*integration, 1.0), plan, trajectory=trajectory)
    model._steps += steps
    model._block_learner.continues = False
    return memoryview(trajectory).toreadonly().cast("B").cast("f", (steps, first.batch, width))


def _recorded_layer(layer_count: int, record_layer: SupportsIndex) -> int:
    """The place of the layer `record_layer` selects, counted from the end where it is negative."""
    place = index(record_layer)
    place += layer_count if place < 0 else 0
    if not 0 <= place < layer_count:
        raise IndexError("record_layer is out of range")
    return place


def train_population_blocks(population: GLEPopulation, inputs: PopulationFrames, targets: PopulationFrames,
                            **options: Unpack[BlockSettings]) -> tuple[float, ...]:
    """What `GLEPopulation.train_blocks` does: every network in the same launches. Returns one loss per network."""
    if population._gpu is None:
        raise RuntimeError("block learning runs on a GPU backend that has the block kernels")
    batch, width, outputs = population._shape[0][0], population._shape[0][1], population._shape[-1][2]
    frames, wanted = population._packed(inputs, width, "inputs"), population._packed(targets, outputs, "targets")
    steps = len(frames) // (population._count * batch * width)
    if steps == 0 or len(wanted) != population._count * steps * batch * outputs:
        raise ValueError("every network's inputs and targets must hold the same number of frames, and at least one")
    loss = _train(population, frames, wanted, batch, steps, **options)
    return loss if isinstance(loss, tuple) else (loss,)


def _train(owner: Trained, frames: Floats, wanted: Floats, batch: int, steps: int, *, block: int, dt: float,
           tau_m: float, tau_r: float, eta: float, boundary: Boundary, forgetting: float, whiten: float,
           whiten_cut: float | None, whiten_band: float, weight_decay: float, optimizer: BlockOptimizer,
           momentum: float, nesterov: bool, betas: tuple[float, float] | None, epsilon: float | None, damping: float,
           curvature_decay: float, trust: bool, probe_seed: SupportsIndex, probe_every: int, damping_floor: float,
           step_bound: float | None, matrix_precision: MatrixPrecision, tape_precision: TapePrecision,
           curvature_block: int, invert_every: int, first_sample: int, whole_batch: int | None,
           before_step: BeforeStep | None) -> Losses:
    """Trains a network, or every network of a population, on frames and targets packed network by network.

    Starting moments the owner keeps none of yet builds its GPU state anew, so nothing here holds the GPU state from
    before: its device memory goes before the new state takes its own.
    """
    _check_learns_blocks(owner._gpu)
    _, dt, tau_m, tau_r, eta = _step_parameters(1, dt, tau_m, tau_r, eta)
    integration = dt, tau_m, tau_r, eta, _weight_keep(eta, weight_decay)
    if before_step is not None and not callable(before_step):
        raise TypeError("before_step expects a function that takes a BlockPause")
    settings = _settings(block, boundary, forgetting, whiten, whiten_cut, whiten_band, integration[0], matrix_precision,
                         _samples(first_sample, whole_batch, batch),
                         _tape_precision(tape_precision, matrix_precision, block, _check_learns_blocks(owner._gpu)))
    learner = owner._block_learner
    if optimizer in _CURVATURES:
        newton: CurvatureSettings = {
                  "curvature": optimizer, "damping": damping, "curvature_decay": curvature_decay, "trust": trust,
                  "seed": index(probe_seed), "probe_every": _probe_interval(probe_every), "shapes": _layer_shapes(owner),
                  "before_step": before_step, "weight_decay": weight_decay,
                  "curvature_block": _curvature_block(curvature_block), "invert_every": _inversion_interval(invert_every),
                  **_bounds(damping_floor, step_bound)}
        loss = learner.train_gauss_newton(frames, wanted, batch, steps, integration, settings, newton)
    else:
        descent = _descent(optimizer, momentum, nesterov, betas, epsilon, owner._adam_steps)
        owner._start_moments(_wanted_moments(descent[0], descent[2]))
        # Block `number` of the call takes Adam's step that many steps past the call's first.
        def descents(number: int) -> DescentRule:
            return _descent(optimizer, momentum, nesterov, betas, epsilon, owner._adam_steps + number)

        loss = learner.train(frames, wanted, batch, steps, integration, settings, descents, before_step)
        owner._adam_steps += -(-steps // block) if descent[2]["stepping"] else 0
    owner._steps += steps
    return loss


def _check_learns_blocks(gpu: GPUTraining | None) -> GPUTraining:
    """Return `gpu`, or raise unless it is GPU state whose backend has the block kernels and whose layers take credit
    through their forward weights."""
    if gpu is None or not gpu.learns_blocks:
        raise RuntimeError("block learning runs on a GPU backend that has the block kernels")
    if gpu.has_backward_weights:
        raise ValueError("block learning carries credit through the forward weights; the layers must have no "
                         "backward weights")
    return gpu

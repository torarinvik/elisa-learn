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
from typing import TYPE_CHECKING, SupportsIndex, TypeVar

from .._arguments import _finite_fp32, _step_parameters, _weight_keep
from .._callers import Closed, Gone
from .._descent import _descent, _wanted_moments
from .._layers import _sequence_buffer
from ..networks import _block_learner as library
from ..networks._dense_network import Rule
from ._block_calls import Lessons, taught
from ._curvature import INSTEAD, Curvature
from ._trainer import BlockPlan

if TYPE_CHECKING:
    from collections.abc import Sequence

    from typing_extensions import Unpack

    from .._population import GLEPopulation
    from .._types import (BeforeStep, BlockOptimizer, BlockSettings, Boundary, DescentRule, Floats, Losses,
                          MatrixPrecision, NetworkFrames, PlanSettings, PopulationFrames, StepBounds, TapePrecision, Trained,
                          Widths)
    from ._gpu import GPUTraining
    from ._trainer import Trainer

    Holder = TypeVar("Holder", bound=Trainer)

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
# The optimizers that divide each layer's gradient by a Kronecker-factored curvature: probes, the block's reverse rerun on
# random output errors, estimate the Gauss-Newton matrix; the outer products of the training gradient itself make the
# empirical Fisher.
_CURVATURES = ("gauss_newton", "empirical_fisher")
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
                    gpu: Trainer) -> int:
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
    if type(probe_every) is not int or not 1 <= probe_every < _COUNTER_RANGE:
        raise ValueError("probe_every expects a positive number of blocks, below 2^32")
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


class BlockLearner(Closed):
    """What a network or a population on a GPU has learned in blocks, which the library keeps with its copy."""

    curvatures = Gone(f"`curvature` shows the first network's, and {INSTEAD}")
    accepted = Gone("the first number of `judged` says how many steps the trust region kept")
    rejected = Gone("the second number of `judged` says how many steps the trust region took back")

    def __init__(self, model: Trained) -> None:
        self._model = model
        # Whether the next chunk follows the last block of a network on the CPU, whose blocks other libraries take.
        self._follows = False

    @property
    def _gpu(self) -> GPUTraining:
        """The copy that the library keeps, which a model has whenever it learns in blocks."""
        gpu = self._model._gpu
        assert gpu is not None
        return gpu

    @property
    def continues(self) -> bool:
        """Whether the next chunk follows the last block in time, so that its first block may fit the gains."""
        return self._follows if self._model._gpu is None else bool(self._gpu._report().continues)

    @continues.setter
    def continues(self, value: bool) -> None:
        if self._model._gpu is None:
            self._follows = value
        elif self.continues != value:
            self._gpu.follow_on(value)

    @property
    def curvature(self) -> Curvature | None:
        """The first network's curvature, once a step has estimated it."""
        return self._gpu.curvature() if self._gpu._report().curvature else None

    @property
    def judged(self) -> tuple[int, int]:
        """How many steps the trust region kept, and how many it took back."""
        report = self._gpu._report()
        return report.kept, report.refused

    def train(self, frames: Floats, targets: Floats, batch: int, steps: int, integration: Sequence[float],
              settings: PlanSettings, descent: DescentRule, *, supervised: int) -> Losses:
        """Tape, reverse and step along every block in one submission, on targets that `supervised` tells how to read."""
        plan = _plan(settings, _credit_phases(settings) | _STEP, False, supervised=supervised)
        return self._gpu.run_blocks(frames, targets, batch, steps, integration, plan, descent)


def _layer_shapes(owner: Trained) -> list[Widths]:
    """Each layer's outputs and inputs, of a network or of each network of a population."""
    shape = getattr(owner, "_shape", None)
    if shape is not None:
        return [(outputs, inputs) for _, inputs, outputs in shape]
    return [(layer.outputs, layer.inputs) for layer in owner._layers]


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
    gpu, first = model._gpu, model._layers[0]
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
    trajectory = gpu.answer_in_blocks(frames, steps, recorded, block, integration, _passes(settings))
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
    """Trains a network, or every network of a population, on frames and targets packed network by network."""
    gpu = _check_learns_blocks(owner._gpu)
    _, dt, tau_m, tau_r, eta = _step_parameters(1, dt, tau_m, tau_r, eta)
    _weight_keep(eta, weight_decay)
    if before_step is not None and not callable(before_step):
        raise TypeError("before_step expects a function that takes a BlockPause")
    settings = _settings(block, boundary, forgetting, whiten, whiten_cut, whiten_band, dt, matrix_precision,
                         _samples(first_sample, whole_batch, batch),
                         _tape_precision(tape_precision, matrix_precision, block, gpu))
    plan = _block_plan(settings, optimizer, damping, curvature_decay, trust, probe_seed, probe_every, damping_floor, step_bound,
                       curvature_block, invert_every)
    rule = _rule((dt, tau_m, tau_r, eta), weight_decay, owner, optimizer, momentum, nesterov, betas, epsilon)
    losses = taught(gpu, rule, plan, _details(settings), Lessons(frames, wanted, steps, array("d", (eta,))), before_step)
    return tuple(losses) if gpu.networks > 1 else losses[0]


def _rule(integration: Sequence[float], weight_decay: float, owner: Trained, optimizer: BlockOptimizer, momentum: float,
          nesterov: bool, betas: tuple[float, float] | None, epsilon: float | None) -> Rule:
    """What the library's steps follow, once the owner keeps the moments that they need. A curvature needs none."""
    if optimizer in _CURVATURES:
        return Rule(*integration, weight_decay)
    momentum, nesterov, adam = _descent(optimizer, momentum, nesterov, betas, epsilon, owner._adam_steps)
    owner._start_moments(_wanted_moments(momentum, adam))
    return Rule(*integration, weight_decay, momentum, adam["second_decay"], adam["epsilon"], nesterov=nesterov,
                adam=adam["stepping"])


def _block_plan(settings: PlanSettings, optimizer: BlockOptimizer, damping: float, curvature_decay: float, trust: bool,
                probe_seed: SupportsIndex, probe_every: int, damping_floor: float, step_bound: float | None, curvature_block: int,
                invert_every: int, sequence: int = 0) -> library.BlockPlan:
    """How the library takes blocks with these settings, which are checked."""
    plan = library.BlockPlan(settings["length"], sequence, settings["forgetting"], settings["strength"], settings["cut"],
                             settings["band"], calibrated=settings["boundary"])
    if optimizer in _CURVATURES:
        bounds = _bounds(damping_floor, step_bound)
        plan.damping, plan.damping_floor = damping, bounds["damping_floor"]
        plan.curvature_decay, plan.step_bound = curvature_decay, bounds["step_bound"] or 0.0
        plan.curvature, plan.trust = library._CURVATURES[optimizer], bool(trust)
        plan.probe_every, plan.invert_every = _probe_interval(probe_every), _inversion_interval(invert_every)
        plan.curvature_block, plan.probe_seed = _curvature_block(curvature_block), index(probe_seed) % _COUNTER_RANGE
    return plan


def _passes(settings: PlanSettings) -> library.PassPlan:
    return library.PassPlan(_PASSES, settings["products"], _INPUT_HALVES, settings["rates"])


def _details(settings: PlanSettings) -> library.BlockDetails:
    """Which samples of a larger batch the call has, and how the device takes the blocks."""
    return library.BlockDetails(library.SampleRange(settings["first_sample"], settings["whole_batch"]), _passes(settings))


def _check_learns_blocks(gpu: Holder | None) -> Holder:
    """Return `gpu`, or raise unless it is GPU state whose backend has the block kernels and whose layers take credit
    through their forward weights."""
    if gpu is None or not gpu.learns_blocks:
        raise RuntimeError("block learning runs on a GPU backend that has the block kernels")
    if gpu.has_backward_weights:
        raise ValueError("block learning carries credit through the forward weights; the layers must have no "
                         "backward weights")
    return gpu

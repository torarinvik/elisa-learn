"""What the calls of this package take and return, for type checkers.

Nothing here is imported while a program runs. A program that names one of these types imports it under
`typing.TYPE_CHECKING`. `tests/test_types.py` compares the settings with the methods that take them.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    import os
    from array import array
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from ctypes import Array, _Pointer
    from typing import Any, SupportsIndex, Union

    from typing_extensions import Buffer, NotRequired, TypeAlias

    from ._credit._buffers import _PackedGates
    from ._gpu_training._blocks import BlockLearner
    from ._gpu_training._gpu import GPUTraining
    from ._gpu_training._pause import BlockPause
    from ._layers import DenseGLE
    from .networks._between_passes import BetweenPasses
    from ._live import LiveValues

    FilePath = Union[str, os.PathLike[str]]
    # What `random.Random` takes as its seed.
    Seed = Union[int, float, str, bytes, bytearray, None]
    # A backend, for its default device, or a GPU backend and the number of one of its devices, such as "cuda:1".
    Device = Union[Literal["cpu", "metal", "cuda", "rocm"], str]
    # One step of a batch, flat or row by row.
    Matrix = Union[Iterable[float], Sequence[Sequence[float]], Buffer]
    # The steps of one network, and one entry of them for every network or for every sequence.
    NetworkFrames = Union[Iterable[Matrix], Buffer]
    PopulationFrames = Union[Iterable[NetworkFrames], Buffer]
    # The sequences of one network and of every network.
    NetworkSequences = Union[Iterable[NetworkFrames], Buffer]
    PopulationSequences = Union[Iterable[NetworkSequences], Buffer]
    # Rows of numbers, one after another or each apart.
    Rows = Union[Iterable[float], Iterable[Iterable[float]], Buffer]
    # Numbers in a buffer, or in sequences of any depth, where None stands for a missing one.
    Numbers: TypeAlias = Union[Buffer, Iterable[Union[float, None, "Numbers"]]]
    # Numbers in one run, which the library reads and fills in place.
    Floats = Union[array[float], memoryview[float], LiveValues]
    # The same in a record that the CPU backend borrows for a call. Its generated declarations name a list there, though it
    # takes any buffer, so nothing closer than this can be handed to it.
    Lent: TypeAlias = Any
    # A whole such record, where one function or one attribute alone knows its fields.
    LentRecord: TypeAlias = Any
    # Numbers for the backend: a sequence of them, or a buffer.
    Values = Union[Sequence[float], Buffer]
    # How much of each value the layers read, by the layer's position.
    Gates = Union[Mapping[int, Numbers], _PackedGates]
    # What ctypes lends the library: a pointer or an array, and None where there is nothing to lend.
    Borrowed = Union[_Pointer[Any], Array[Any], None]
    # The steps of a batch's rates, as `predict` returns them or as nested lists.
    RateFrames = Union[memoryview, memoryview[float], Iterable[Iterable[Iterable[float]]]]
    # What the measures take: rows of rates, or steps of them, and also one value for each row.
    Rates = Union[Buffer, Iterable[Iterable[float]], Iterable[Iterable[Iterable[float]]]]
    Measurable = Union[Rates, Iterable[float]]
    Labels = Union[Buffer, Iterable[SupportsIndex]]
    # A layer's outputs and inputs, and its batch, inputs and outputs.
    Widths = tuple[int, int]
    LayerShape = tuple[int, int, int]
    # A call's loss: one number, or one for each network of a population.
    Losses = Union[float, tuple[float, ...]]
    # The numbers of the examples in each batch.
    Batches = Union[Iterable[Iterable[SupportsIndex]], Buffer]
    # The action of each row at every step, None where there is none, and actions or events as 32-bit codes from one up.
    Actions = Union[Iterable[Iterable[Union[SupportsIndex, None]]], Buffer]
    Codes = Union[array[int], memoryview]
    # Which events each action may have: where its own begin among all of them, and their codes.
    EventSchema = tuple[array[int], array[int]]
    # Frames of every example, as examples kept on a device are made from them.
    Examples = Union[Iterable[Iterable[Iterable[float]]], Buffer]
    # A network's rates with the loss of a call, one of them, or neither, as the call asks.
    RunResult = Union[float, memoryview[float], tuple[float, memoryview[float]], None]
    # The learning rate of a pass, by its number from zero.
    Schedule = Callable[[int], float]
    # dt, tau_m, tau_r and eta.
    Timing = tuple[float, float, float, float]
    # The optimizer, momentum, nesterov, betas and epsilon as a call takes them, and what `_descent` makes of them.
    DescentChoice = tuple[str, float, bool, Union[Iterable[float], None], Union[float, None]]
    DescentRule = tuple[float, bool, "AdamRule"]
    # Eta and what decay leaves of a weight, and then the same rule.
    PaceRule = tuple[float, float, float, bool, "AdamRule"]
    # pal_noise, pal_rate, pal_decay and pal_seed.
    AlignmentChoice = tuple[float, float, Union[float, None], SupportsIndex]
    # The parts of a layer, None where it has none.
    LayerParts = Sequence[Union[Floats, None]]
    # What every layer has: weights, bias, soma, error state, rates, errors and feedback.
    StateBuffers = tuple[Floats, Floats, Floats, Floats, Floats, Floats, Floats]
    # dt, tau_m, tau_r, eta, eta_backward and what decay leaves of a weight, as every step takes them.
    Integration = tuple[float, float, float, float, float, float]
    BeforeStep = Callable[[BlockPause], object]
    # What a population's fit by the library takes: the lessons as they were given and packed for each network, the steps,
    # the passes, the schedule, the timing, what is held out, and the settings of `train`.
    PopulationFit = tuple[tuple[PopulationFrames, PopulationFrames], tuple[Sequence[Floats], Sequence[Floats]], int, int,
                          Union[Schedule, None], Timing, Union[tuple[PopulationFrames, PopulationFrames], None],
                          "PopulationStep"]

Activation = Literal["linear", "tanh", "logistic", "relu", "softmax", "leaky_relu", "elu", "softplus"]
Initialization = Literal["glorot", "he", "uniform"]
Optimizer = Literal["sgd", "adam"]
BlockOptimizer = Literal["sgd", "adam", "gauss_newton", "empirical_fisher"]
MatrixPrecision = Literal["single", "half", "plain_half"]
TapePrecision = Literal["single", "half"]
Boundary = Literal["zero", "calibrated"]
Credit = Literal["reverse", "traces"]


class LayerOptions(TypedDict, total=False):
    """What `DenseGLE.initialized` takes besides the widths, the scheme, the seed and the activation."""
    scale: float | None
    backward_initialization: Initialization | None
    bias: Iterable[float] | None
    tau_m: Iterable[float] | None
    tau_r: Iterable[float] | None
    backward_weights: Matrix | None
    aligned_weights: Matrix | None
    eta_scale: float
    learns_time_constants: bool
    plasticity: float | Iterable[float] | None


class NetworkOptions(LayerOptions, total=False):
    """What `MultilayerGLE.from_widths` takes besides the widths, the seed and the device."""
    activation: Activation
    output_activation: Activation
    initialization: Initialization


class ModelOptions(TypedDict, total=False):
    """What sets a layer apart from a plain one, as `DenseGLE` takes it."""
    activation: Activation
    tau_m: Iterable[float] | None
    tau_r: Iterable[float] | None
    backward_weights: Matrix | None
    aligned_weights: Matrix | None
    eta_scale: float
    learns_time_constants: bool
    plasticity: float | Iterable[float] | None


class ConstructorOptions(ModelOptions, total=False):
    """What `DenseGLE` takes besides the widths and the weights."""
    bias: Iterable[float] | None


class Dynamics(TypedDict):
    """The time step and the time constants, which every call needs."""
    dt: float
    tau_m: float
    tau_r: float


class HeldTiming(Dynamics, total=False):
    """What a fit tells its score of the network's time."""
    threads: SupportsIndex | None


class EvaluationSettings(HeldTiming, total=False):
    """What `predict` and `evaluate` take."""
    from_rest: bool
    repeat: SupportsIndex


class _Descent(TypedDict, total=False):
    weight_decay: float
    momentum: float
    nesterov: bool
    betas: tuple[float, float] | None
    epsilon: float | None


class DescentOptions(_Descent, total=False):
    """What moves the weights of a `SignalTrainer` and of the learners built on it."""
    optimizer: Optimizer


class StepOptions(_Descent, total=False):
    """What `LoopTrainer` takes besides the network, its time and the optimizer."""
    threads: SupportsIndex | None


class LessonRule(TypedDict, total=False):
    """How the networks of the C library learn from one lesson, besides `eta`."""
    weight_decay: float
    momentum: float | None
    nesterov: bool
    second_decay: float
    epsilon: float


class RowOptions(DescentOptions, total=False):
    """What `RowTrainer` takes besides the network."""
    credit: Credit
    trace_decay: float | Iterable[float]
    threads: SupportsIndex | None


class TrainerOptions(Dynamics, RowOptions):
    """What `SignalTrainer` takes besides the network."""


class PopulationStep(_Descent, total=False):
    """The settings of `GLEPopulation.train` that a fit hands on to it."""
    eta_backward: float
    optimizer: Optimizer
    pal_noise: float
    pal_rate: float
    pal_decay: float | None
    pal_seed: SupportsIndex
    threads: SupportsIndex | None


class NetworkStep(PopulationStep, total=False):
    """The settings of `MultilayerGLE.train` that a fit hands on to it."""
    eta_tau: float
    vectorized: bool


class PopulationTraining(Dynamics, PopulationStep):
    """What `GLEPopulation.train` takes."""
    eta: float


class RunSettings(PopulationTraining, total=False):
    """What `MultilayerGLE.run` takes besides `record_layer`."""
    eta_tau: float


class TrainingSettings(RunSettings, total=False):
    """What `MultilayerGLE.train` takes besides `record_layer`."""
    vectorized: bool


class _Curvature(Dynamics, _Descent, total=False):
    optimizer: BlockOptimizer
    whiten: float
    whiten_cut: float | None
    whiten_band: float
    damping: float
    curvature_decay: float
    probe_seed: SupportsIndex
    probe_every: int
    damping_floor: float
    step_bound: float | None
    matrix_precision: MatrixPrecision
    tape_precision: TapePrecision
    curvature_block: int
    invert_every: int


class SequenceSettings(_Curvature):
    """What `train_sequences` and `train_examples` take."""
    eta: float | Iterable[float]


class _Blocks(_Curvature, total=False):
    boundary: Boundary
    forgetting: float
    trust: bool
    first_sample: int
    whole_batch: int | None
    before_step: BeforeStep | None


class BlockSettings(_Blocks):
    """What `train_blocks` takes."""
    block: int
    eta: float


class LibraryRule(Dynamics, total=False):
    """How a network of the C library integrates and learns."""
    eta: float
    weight_decay: float
    momentum: float | None
    nesterov: bool
    second_decay: float
    epsilon: float
    eta_backward: float
    pal_noise: float
    pal_rate: float
    pal_decay: float | None
    pal_seed: int
    eta_tau: float
    threads: int | None
    adam: bool | None


class FitRule(LibraryRule, total=False):
    """How the C library takes the steps of a fit."""
    vectorized: bool


class FitPlan(TypedDict):
    """How the C library goes through the passes of a fit."""
    patience: int
    min_delta: float
    restore_best: bool
    chunk_steps: int
    repeat: int
    shuffle: bool
    hold: int
    seed: int
    reset_each_epoch: bool


class ObservedPlan(FitPlan, total=False):
    """A plan of a fit that may have something between its passes."""
    between: BetweenPasses


class LayerState(TypedDict):
    """A layer in a checkpoint."""
    batch: int
    inputs: int
    outputs: int
    weights: list[float]
    bias: list[float]
    soma: list[float]
    error_state: list[float]
    rates: list[float]
    errors: list[float]
    feedback: list[float]
    activation: NotRequired[Activation]
    tau_m: NotRequired[list[float]]
    tau_r: NotRequired[list[float]]
    backward_weights: NotRequired[list[float]]
    error_slope: NotRequired[list[float]]
    aligned_weights: NotRequired[list[float]]
    velocity: NotRequired[list[float]]
    second_moment: NotRequired[list[float]]
    time_state: NotRequired[list[float]]
    time_moments: NotRequired[list[float]]
    plasticity: NotRequired[list[float]]
    eta_scale: NotRequired[float]
    learns_time_constants: NotRequired[bool]


class AdamCount(TypedDict, total=False):
    adam_steps: int


class Checkpoint(AdamCount):
    """A network as `state_dict` gives it."""
    version: int
    steps: NotRequired[int]
    layers: list[LayerState]


class PopulationMetrics(TypedDict):
    seconds: float
    allocated_bytes: int


class DeviceMetrics(PopulationMetrics):
    phase_seconds: tuple[float, ...] | None


class ClassScore(TypedDict):
    precision: float
    recall: float
    f1: float
    support: int


class LayerRecord(TypedDict):
    """A CPU layer's buffers, as the CPU backend borrows them."""
    weights: Lent
    bias: Lent
    soma: Lent
    error_state: Lent
    rates: Lent
    errors: Lent
    feedback: Lent
    eta_scale: float
    velocity: Lent
    second_moment: Lent
    plasticity: Lent


class LayerModel(TypedDict):
    """What sets a layer apart from a plain one, as the CPU backend takes it."""
    activation: int
    tau_m: Buffer
    tau_r: Buffer
    backward: Buffer
    error_slope: Buffer
    aligned: Buffer
    time_rate: float
    time_state: Buffer
    time_moments: Buffer


class AdamRule(TypedDict):
    """Adam's settings for one chunk, as every backend takes them."""
    stepping: bool
    second_decay: float
    epsilon: float
    first_step: int


class BlockTiming(Dynamics):
    """How a block of a `SignalTrainer` runs, as the CPU backend takes it."""
    batch: int
    steps: int
    elapsed: Lent
    gates: Lent
    threads: int
    fresh: bool


class Pace(TypedDict):
    """How a step moves the weights, as the CPU backend takes it."""
    eta: float
    weight_keep: float
    momentum: float
    nesterov: bool
    adam: AdamRule


class Goal(TypedDict):
    """What the library needs to find the signals of an objective by itself."""
    aim: int
    weight: float
    precision: Lent
    floor: float
    even: float
    parts: int
    any_right: bool


class BlockPractice(TypedDict):
    """How a fit of blocks goes, as the CPU backend takes it."""
    goal: Goal
    pace: Pace
    timing: BlockTiming
    decays: Lent
    partners: Lent


class Lessons(TypedDict):
    """How a fit of rows goes through its examples, as the CPU backend takes it."""
    rows: int
    count: int
    shuffled: bool
    seed: int
    threads: int


class AlignmentRule(TypedDict):
    """The settings of Phaseless Alignment Learning for one chunk, as every backend takes them."""
    deviation: float
    rate: float
    decay: float
    seed: int
    first_step: int


class PlanSettings(TypedDict):
    """What every block of a call shares, by the names of `BlockPlan`'s fields."""
    length: int
    boundary: int
    forgetting: float
    strength: float
    cut: float
    band: float
    products: int
    first_sample: int
    whole_batch: int
    rates: int


class StepBounds(TypedDict):
    damping_floor: float
    step_bound: float | None


class CurvatureSettings(StepBounds):
    """What a learner's curvature steps are made from."""
    curvature: BlockOptimizer
    damping: float
    curvature_decay: float
    trust: bool
    seed: int
    probe_every: int
    shapes: Sequence[Widths]
    before_step: NotRequired[BeforeStep | None]
    weight_decay: float
    curvature_block: int
    invert_every: int


class Trained(Protocol):
    """What block learning needs of a network or of a population."""
    _gpu: GPUTraining | None
    _block_learner: BlockLearner

    @property
    def _steps(self) -> int: ...
    @_steps.setter
    def _steps(self, value: int) -> None: ...
    @property
    def _adam_steps(self) -> int: ...
    @_adam_steps.setter
    def _adam_steps(self, value: int) -> None: ...
    @property
    def _layers(self) -> Sequence[DenseGLE]: ...
    @property
    def device(self) -> Device: ...
    def reset_state(self) -> None: ...
    def _start_moments(self, names: tuple[str, ...]) -> None: ...
    def train_blocks(self, inputs: Buffer, targets: Buffer, *, block: int, dt: float, tau_m: float, tau_r: float,
                     eta: float, boundary: Boundary = ..., forgetting: float = ...,
                     trust: bool = ...) -> float | tuple[float, ...]: ...

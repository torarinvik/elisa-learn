from array import array
from collections.abc import Callable, Hashable, Iterable, Sequence
import os
import sys
from typing import Generic, Literal, NamedTuple, SupportsIndex, TypedDict, TypeVar, overload

if sys.version_info >= (3, 12):
    from collections.abc import Buffer
else:
    from typing_extensions import Buffer
if sys.version_info >= (3, 11):
    from typing import NotRequired
else:
    from typing_extensions import NotRequired

from ._actor_batch import BatchActorCritic as BatchActorCritic
from ._context_recognition import ContextBelief as ContextBelief, SuccessorContextFilter as SuccessorContextFilter
from ._gpu_training._prediction_replay import ReplayBatches as ReplayBatches, SuccessorReplay as SuccessorReplay
from ._outcome_successor import EncodedOutcomes as EncodedOutcomes, OutcomeReplay as OutcomeReplay, OutcomeSuccessor as OutcomeSuccessor, SuccessorEvent as SuccessorEvent
_Matrix = Iterable[float] | Sequence[Sequence[float]] | Buffer
_Initialization = Literal["glorot", "he", "uniform"]
_Activation = Literal["linear", "tanh", "logistic", "relu", "softmax", "leaky_relu", "elu", "softplus"]
_Optimizer = Literal["sgd", "adam"]
# Block learning also takes the curvature steps: the Gauss-Newton matrix, or the empirical Fisher.
_BlockOptimizer = Literal["sgd", "adam", "gauss_newton", "empirical_fisher"]

class DenseGLE:
    batch: int
    inputs: int
    outputs: int
    weights: array[float]
    bias: array[float]
    soma: array[float]
    error_state: array[float]
    rates: array[float]
    errors: array[float]
    feedback: array[float]
    activation: _Activation
    tau_m: array[float] | None
    tau_r: array[float] | None
    backward_weights: array[float] | None
    error_slope: array[float] | None
    aligned_weights: array[float] | None
    eta_scale: float
    velocity: array[float]
    second_moment: array[float]

    def __init__(self, batch: SupportsIndex, inputs: SupportsIndex, outputs: SupportsIndex,
                 weights: _Matrix, *, bias: Iterable[float] | None = None,
                 activation: _Activation = "linear", tau_m: Iterable[float] | None = None,
                 tau_r: Iterable[float] | None = None, backward_weights: _Matrix | None = None,
                 aligned_weights: _Matrix | None = None, eta_scale: float = 1.0) -> None: ...
    @classmethod
    def initialized(cls, batch: SupportsIndex, inputs: SupportsIndex, outputs: SupportsIndex, *,
                    initialization: _Initialization = "glorot", scale: float | None = None,
                    seed: int | None = None, backward_initialization: _Initialization | None = None,
                    bias: Iterable[float] | None = None, activation: _Activation = "linear",
                    tau_m: Iterable[float] | None = None, tau_r: Iterable[float] | None = None,
                    backward_weights: _Matrix | None = None,
                    aligned_weights: _Matrix | None = None, eta_scale: float = 1.0) -> DenseGLE: ...
    @property
    def is_plain(self) -> bool: ...
    @property
    def rates_view(self) -> memoryview: ...
    @property
    def feedback_view(self) -> memoryview: ...
    def reset_state(self) -> None: ...
    def advance(self, inputs: _Matrix, signals: _Matrix, *, steps: SupportsIndex = 1,
                dt: float, tau_m: float, tau_r: float, eta: float) -> None: ...

class TwoLayerGLE:
    hidden: DenseGLE
    output: DenseGLE

    def __init__(self, batch: SupportsIndex, inputs: SupportsIndex, hidden: SupportsIndex,
                 outputs: SupportsIndex, hidden_weights: _Matrix, output_weights: _Matrix) -> None: ...
    def reset_state(self) -> None: ...
    def advance(self, inputs: _Matrix, signals: _Matrix, *, steps: SupportsIndex = 1,
                dt: float, tau_m: float, tau_r: float, eta: float) -> None: ...

def _matrix(values: _Matrix, rows: int, columns: int, name: str, *,
            state: Sequence[array[float]] = (), borrow: bool = False) -> array[float] | memoryview: ...


class _LayerState(TypedDict):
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
    activation: NotRequired[_Activation]
    tau_m: NotRequired[list[float]]
    tau_r: NotRequired[list[float]]
    backward_weights: NotRequired[list[float]]
    error_slope: NotRequired[list[float]]
    aligned_weights: NotRequired[list[float]]
    velocity: NotRequired[list[float]]
    second_moment: NotRequired[list[float]]
    eta_scale: NotRequired[float]

class _Checkpoint(TypedDict):
    version: int
    steps: NotRequired[int]
    adam_steps: NotRequired[int]
    layers: list[_LayerState]

class _DeviceMetrics(TypedDict):
    seconds: float
    allocated_bytes: int
    phase_seconds: tuple[float, float, float] | None

# A backend, for its default device, or a GPU backend and the number of one of its devices, such as "cuda:1".
_Device = Literal["cpu", "metal", "cuda", "rocm"] | str

_Loss = TypeVar("_Loss", float, tuple[float, ...])

class FitHistory(list[_Loss], Generic[_Loss]):
    validation: list[_Loss]
    scores: list[_Loss]
    best_epoch: int | None
    seconds: list[float]

class BlockMemory(NamedTuple):
    address: int
    values: int
    stream: int
    network_stride: int
    gradient_values: int

class BlockPause:
    kind: Literal["gradient", "probe", "replay"]
    block: int
    steps: int
    batch: int
    losses: list[float]
    @property
    def networks(self) -> int: ...
    def gradient(self, network: int = 0) -> array[float]: ...
    def set_gradient(self, values: Iterable[float], network: int = 0) -> None: ...
    def calibration(self, network: int = 0) -> array[float]: ...
    def set_calibration(self, values: Iterable[float], network: int = 0) -> None: ...
    @property
    def memory(self) -> BlockMemory: ...

class MultilayerGLE:
    def __init__(self, layers: Iterable[DenseGLE], *, device: _Device = "cpu") -> None: ...
    @property
    def device(self) -> _Device: ...
    @property
    def device_metrics(self) -> _DeviceMetrics | None: ...
    @property
    def layers(self) -> tuple[DenseGLE, ...]: ...
    def reset_state(self) -> None: ...
    @overload
    def run(self, inputs: Iterable[_Matrix], signals: Iterable[_Matrix], *,
            dt: float, tau_m: float, tau_r: float, eta: float, eta_backward: float = 0.0, weight_decay: float = 0.0,
            momentum: float = 0.0, nesterov: bool = False, optimizer: _Optimizer = "sgd",
            betas: tuple[float, float] | None = None, epsilon: float | None = None, pal_noise: float = 0.0,
            pal_rate: float = 0.0, pal_decay: float | None = None,
            pal_seed: SupportsIndex = 0, record_layer: None = None, threads: SupportsIndex | None = None) -> None: ...
    @overload
    def run(self, inputs: Iterable[_Matrix], signals: Iterable[_Matrix], *,
            dt: float, tau_m: float, tau_r: float, eta: float, eta_backward: float = 0.0, weight_decay: float = 0.0,
            momentum: float = 0.0, nesterov: bool = False, optimizer: _Optimizer = "sgd",
            betas: tuple[float, float] | None = None, epsilon: float | None = None, pal_noise: float = 0.0,
            pal_rate: float = 0.0, pal_decay: float | None = None,
            pal_seed: SupportsIndex = 0, record_layer: SupportsIndex,
            threads: SupportsIndex | None = None) -> memoryview: ...
    @overload
    def train(self, inputs: Iterable[_Matrix] | Buffer, targets: Iterable[_Matrix] | Buffer, *,
              dt: float, tau_m: float, tau_r: float, eta: float, eta_backward: float = 0.0, weight_decay: float = 0.0,
              momentum: float = 0.0, nesterov: bool = False, optimizer: _Optimizer = "sgd",
              betas: tuple[float, float] | None = None, epsilon: float | None = None, pal_noise: float = 0.0,
              pal_rate: float = 0.0, pal_decay: float | None = None,
              pal_seed: SupportsIndex = 0, record_layer: None = None, vectorized: bool = False,
              threads: SupportsIndex | None = None) -> float: ...
    @overload
    def train(self, inputs: Iterable[_Matrix] | Buffer, targets: Iterable[_Matrix] | Buffer, *,
              dt: float, tau_m: float, tau_r: float, eta: float, eta_backward: float = 0.0, weight_decay: float = 0.0,
              momentum: float = 0.0, nesterov: bool = False, optimizer: _Optimizer = "sgd",
              betas: tuple[float, float] | None = None, epsilon: float | None = None, pal_noise: float = 0.0,
              pal_rate: float = 0.0, pal_decay: float | None = None,
              pal_seed: SupportsIndex = 0, record_layer: SupportsIndex, vectorized: bool = False,
              threads: SupportsIndex | None = None) -> tuple[float, memoryview]: ...
    def train_blocks(self, inputs: Iterable[_Matrix] | Buffer, targets: Iterable[_Matrix] | Buffer, *,
                     block: int, dt: float, tau_m: float, tau_r: float, eta: float,
                     boundary: Literal["zero", "calibrated"] = "calibrated", forgetting: float = 0.99,
                     whiten: float = 0.0, whiten_cut: float | None = None, whiten_band: float = 0.0,
                     weight_decay: float = 0.0, optimizer: _BlockOptimizer = "sgd",
                     momentum: float = 0.0, nesterov: bool = False, betas: tuple[float, float] | None = None,
                     epsilon: float | None = None, damping: float = 0.1, curvature_decay: float = 0.95,
                     trust: bool = False, probe_seed: SupportsIndex = 0, probe_every: int = 4,
                     damping_floor: float = 0.01, step_bound: float | None = 0.005,
                     matrix_precision: Literal["single", "half", "plain_half"] = "single",
                     tape_precision: Literal["single", "half"] = "single",
                     curvature_block: int = 0, invert_every: int = 1, first_sample: int = 0,
                     whole_batch: int | None = None,
                     before_step: Callable[[BlockPause], None] | None = None) -> float: ...
    def run_blocks(self, inputs: Iterable[_Matrix] | Buffer, *, block: int, dt: float, tau_m: float, tau_r: float,
                   record_layer: SupportsIndex = -1,
                   matrix_precision: Literal["single", "half", "plain_half"] = "single") -> memoryview: ...
    def train_sequences(self, inputs: Iterable[Iterable[_Matrix] | Buffer] | Buffer,
                        targets: Iterable[Iterable[_Matrix] | Buffer] | Buffer, *,
                        dt: float, tau_m: float, tau_r: float, eta: float | Iterable[float],
                        whiten: float = 0.0, whiten_cut: float | None = None, whiten_band: float = 0.0,
                        weight_decay: float = 0.0, optimizer: _BlockOptimizer = "sgd",
                        momentum: float = 0.0, nesterov: bool = False, betas: tuple[float, float] | None = None,
                        epsilon: float | None = None, damping: float = 0.1, curvature_decay: float = 0.95,
                        probe_seed: SupportsIndex = 0, probe_every: int = 4, damping_floor: float = 0.01,
                        step_bound: float | None = 0.005,
                        matrix_precision: Literal["single", "half", "plain_half"] = "single",
                        tape_precision: Literal["single", "half"] = "single",
                        curvature_block: int = 0, invert_every: int = 1) -> tuple[float, ...]: ...
    def keep_examples(self, inputs: Iterable[Iterable[Iterable[float]]] | Buffer,
                      targets: Iterable[Iterable[Iterable[float]]] | Buffer) -> DeviceExamples: ...
    def train_examples(self, examples: DeviceExamples, batches: Iterable[Iterable[SupportsIndex]] | Buffer, *,
                       dt: float, tau_m: float, tau_r: float, eta: float | Iterable[float],
                       whiten: float = 0.0, whiten_cut: float | None = None, whiten_band: float = 0.0,
                       weight_decay: float = 0.0, optimizer: _BlockOptimizer = "sgd",
                       momentum: float = 0.0, nesterov: bool = False, betas: tuple[float, float] | None = None,
                       epsilon: float | None = None, damping: float = 0.1, curvature_decay: float = 0.95,
                       probe_seed: SupportsIndex = 0, probe_every: int = 4, damping_floor: float = 0.01,
                       step_bound: float | None = 0.005,
                       matrix_precision: Literal["single", "half", "plain_half"] = "single",
                       tape_precision: Literal["single", "half"] = "single",
                       curvature_block: int = 0, invert_every: int = 1) -> tuple[float, ...]: ...
    def state_dict(self) -> _Checkpoint: ...
    @classmethod
    def from_state_dict(cls, checkpoint: _Checkpoint, *, device: _Device = "cpu") -> MultilayerGLE: ...
    def copy(self, *, device: _Device | None = None) -> MultilayerGLE: ...
    def with_batch(self, batch: SupportsIndex, *, device: _Device | None = None) -> MultilayerGLE: ...
    def with_time_constants(self, *, tau_m: Iterable[Iterable[float] | None] | None = None,
                            tau_r: Iterable[Iterable[float] | None] | None = None,
                            device: _Device | None = None) -> MultilayerGLE: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    @classmethod
    def load(cls, path: str | os.PathLike[str], *, device: _Device = "cpu") -> MultilayerGLE: ...
    def load_state_dict(self, checkpoint: _Checkpoint) -> None: ...
    def set_eta_scale(self, layer: SupportsIndex, scale: float) -> None: ...
    def summary(self) -> str: ...
    @classmethod
    def from_widths(cls, batch: SupportsIndex, widths: Iterable[SupportsIndex], *, activation: _Activation = "tanh",
                    output_activation: _Activation = "linear", initialization: _Initialization = "glorot",
                    seed: int = 0, device: _Device = "cpu", **layer_options: object) -> MultilayerGLE: ...
    def predict(self, inputs: Iterable[_Matrix] | Buffer, *, dt: float, tau_m: float, tau_r: float,
                from_rest: bool = False, threads: SupportsIndex | None = None,
                repeat: SupportsIndex = 1) -> memoryview: ...
    def evaluate(self, inputs: Iterable[_Matrix] | Buffer, targets: Iterable[_Matrix] | Buffer, *,
                 dt: float, tau_m: float, tau_r: float, from_rest: bool = False,
                 threads: SupportsIndex | None = None, repeat: SupportsIndex = 1) -> float: ...
    def fit(self, inputs: Iterable[_Matrix] | Buffer, targets: Iterable[_Matrix] | Buffer, *,
            epochs: SupportsIndex, dt: float, tau_m: float, tau_r: float, eta: float,
            chunk_steps: SupportsIndex | None = None, schedule: Callable[[int], float] | None = None,
            reset_each_epoch: bool = True, callback: Callable[[int, float], bool | None] | None = None,
            validation: tuple[Iterable[_Matrix] | Buffer, Iterable[_Matrix] | Buffer] | None = None,
            score: Callable[[MultilayerGLE], float] | None = None,
            patience: SupportsIndex | None = None, restore_best: bool = False, min_delta: float = 0.0,
            shuffle: bool = False, hold: SupportsIndex = 1, seed: SupportsIndex = 0, verbose: bool = False,
            checkpoint: str | os.PathLike[str] | None = None, repeat: SupportsIndex = 1,
            eta_backward: float = 0.0, weight_decay: float = 0.0, momentum: float = 0.0, nesterov: bool = False,
            optimizer: _Optimizer = "sgd",
            betas: tuple[float, float] | None = None, epsilon: float | None = None, pal_noise: float = 0.0,
            pal_rate: float = 0.0, pal_decay: float | None = None, pal_seed: SupportsIndex = 0,
            vectorized: bool = False, threads: SupportsIndex | None = None) -> FitHistory[float]: ...

class _PopulationMetrics(TypedDict):
    seconds: float
    allocated_bytes: int

class DeviceChunk:
    device: _Device
    shape: tuple[int, int, int, int]
    def __len__(self) -> int: ...

class DeviceExamples:
    device: _Device
    shape: tuple[int, int, int, int]
    def __len__(self) -> int: ...

class PopulationFitting:
    def fit(self, inputs: Iterable[Iterable[_Matrix] | Buffer] | Buffer,
            targets: Iterable[Iterable[_Matrix] | Buffer] | Buffer, *, epochs: SupportsIndex, dt: float,
            tau_m: float, tau_r: float, eta: float, chunk_steps: SupportsIndex | None = None,
            schedule: Callable[[int], float] | None = None, reset_each_epoch: bool = True,
            callback: Callable[[int, tuple[float, ...]], bool | None] | None = None,
            validation: tuple[Iterable[Iterable[_Matrix] | Buffer] | Buffer,
                              Iterable[Iterable[_Matrix] | Buffer] | Buffer] | None = None,
            score: Callable[[PopulationFitting], Iterable[float]] | None = None,
            patience: SupportsIndex | None = None, restore_best: bool = False, min_delta: float = 0.0,
            shuffle: bool = False, hold: SupportsIndex = 1, seed: SupportsIndex = 0, verbose: bool = False,
            checkpoint: str | os.PathLike[str] | None = None, repeat: SupportsIndex = 1,
            **settings: object) -> FitHistory[tuple[float, ...]]: ...

class GLEPopulation(PopulationFitting):
    def __init__(self, networks: Iterable[MultilayerGLE], *, device: _Device = "cpu") -> None: ...
    def __len__(self) -> int: ...
    @property
    def device(self) -> _Device: ...
    @property
    def device_metrics(self) -> _PopulationMetrics | None: ...
    def reset_state(self) -> None: ...
    def train(self, inputs: Iterable[Iterable[_Matrix] | Buffer] | Buffer | DeviceChunk,
              targets: Iterable[Iterable[_Matrix] | Buffer] | Buffer | DeviceChunk, *,
              dt: float, tau_m: float, tau_r: float, eta: float, eta_backward: float = 0.0, weight_decay: float = 0.0,
              momentum: float = 0.0, nesterov: bool = False, optimizer: _Optimizer = "sgd",
              betas: tuple[float, float] | None = None, epsilon: float | None = None, pal_noise: float = 0.0,
              pal_rate: float = 0.0, pal_decay: float | None = None,
              pal_seed: SupportsIndex = 0, threads: SupportsIndex | None = None) -> tuple[float, ...]: ...
    def to_device(self, inputs: Iterable[Iterable[_Matrix] | Buffer] | Buffer,
                  targets: Iterable[Iterable[_Matrix] | Buffer] | Buffer) -> tuple[DeviceChunk, DeviceChunk]: ...
    def train_blocks(self, inputs: Iterable[Iterable[_Matrix] | Buffer] | Buffer,
                     targets: Iterable[Iterable[_Matrix] | Buffer] | Buffer, *,
                     block: int, dt: float, tau_m: float, tau_r: float, eta: float,
                     boundary: Literal["zero", "calibrated"] = "calibrated", forgetting: float = 0.99,
                     whiten: float = 0.0, whiten_cut: float | None = None, whiten_band: float = 0.0,
                     weight_decay: float = 0.0, optimizer: _BlockOptimizer = "sgd",
                     momentum: float = 0.0, nesterov: bool = False, betas: tuple[float, float] | None = None,
                     epsilon: float | None = None, damping: float = 0.1, curvature_decay: float = 0.95,
                     trust: bool = False, probe_seed: SupportsIndex = 0, probe_every: int = 4,
                     damping_floor: float = 0.01, step_bound: float | None = 0.005,
                     matrix_precision: Literal["single", "half", "plain_half"] = "single",
                     tape_precision: Literal["single", "half"] = "single",
                     curvature_block: int = 0, invert_every: int = 1, first_sample: int = 0,
                     whole_batch: int | None = None,
                     before_step: Callable[[BlockPause], None] | None = None) -> tuple[float, ...]: ...
    def train_sequences(self, inputs: Iterable[Iterable[Iterable[_Matrix] | Buffer] | Buffer] | Buffer,
                        targets: Iterable[Iterable[Iterable[_Matrix] | Buffer] | Buffer] | Buffer, *,
                        dt: float, tau_m: float, tau_r: float, eta: float | Iterable[float],
                        whiten: float = 0.0, whiten_cut: float | None = None, whiten_band: float = 0.0,
                        weight_decay: float = 0.0, optimizer: _BlockOptimizer = "sgd",
                        momentum: float = 0.0, nesterov: bool = False, betas: tuple[float, float] | None = None,
                        epsilon: float | None = None, damping: float = 0.1, curvature_decay: float = 0.95,
                        probe_seed: SupportsIndex = 0, probe_every: int = 4, damping_floor: float = 0.01,
                        step_bound: float | None = 0.005,
                        matrix_precision: Literal["single", "half", "plain_half"] = "single",
                        tape_precision: Literal["single", "half"] = "single",
                        curvature_block: int = 0, invert_every: int = 1) -> tuple[tuple[float, ...], ...]: ...
    def fit(self, inputs: Iterable[Iterable[_Matrix] | Buffer] | Buffer,
            targets: Iterable[Iterable[_Matrix] | Buffer] | Buffer, *, epochs: SupportsIndex, dt: float,
            tau_m: float, tau_r: float, eta: float, chunk_steps: SupportsIndex | None = None,
            schedule: Callable[[int], float] | None = None, reset_each_epoch: bool = True,
            callback: Callable[[int, tuple[float, ...]], bool | None] | None = None,
            validation: tuple[Iterable[Iterable[_Matrix] | Buffer] | Buffer,
                              Iterable[Iterable[_Matrix] | Buffer] | Buffer] | None = None,
            score: Callable[[GLEPopulation], Iterable[float]] | None = None,
            patience: SupportsIndex | None = None, restore_best: bool = False, min_delta: float = 0.0,
            shuffle: bool = False, hold: SupportsIndex = 1, seed: SupportsIndex = 0, verbose: bool = False,
            checkpoint: str | os.PathLike[str] | None = None, repeat: SupportsIndex = 1,
            eta_backward: float = 0.0, weight_decay: float = 0.0, momentum: float = 0.0, nesterov: bool = False,
            optimizer: _Optimizer = "sgd",
            betas: tuple[float, float] | None = None, epsilon: float | None = None, pal_noise: float = 0.0,
            pal_rate: float = 0.0, pal_decay: float | None = None, pal_seed: SupportsIndex = 0,
            threads: SupportsIndex | None = None) -> FitHistory[tuple[float, ...]]: ...
    def set_eta_scale(self, layer: SupportsIndex, scale: float) -> None: ...
    def load_state_dicts(self, checkpoints: Iterable[_Checkpoint]) -> None: ...
    def copy(self, *, device: _Device | None = None) -> GLEPopulation: ...
    def network(self, position: SupportsIndex, *, device: _Device = "cpu") -> MultilayerGLE: ...
    def evaluate(self, inputs: Iterable[Iterable[_Matrix] | Buffer] | Buffer,
                 targets: Iterable[Iterable[_Matrix] | Buffer] | Buffer, *, dt: float, tau_m: float,
                 tau_r: float, from_rest: bool = False, threads: SupportsIndex | None = None,
                 repeat: SupportsIndex = 1) -> tuple[float, ...]: ...
    @classmethod
    def from_widths(cls, count: SupportsIndex, batch: SupportsIndex, widths: Iterable[SupportsIndex], *,
                    seed: int = 0, device: _Device = "cpu", activation: _Activation = "tanh",
                    output_activation: _Activation = "linear", initialization: _Initialization = "glorot",
                    **layer_options: object) -> GLEPopulation: ...
    def predict(self, inputs: Iterable[Iterable[_Matrix] | Buffer] | Buffer, *, dt: float, tau_m: float,
                tau_r: float, from_rest: bool = False, threads: SupportsIndex | None = None,
                repeat: SupportsIndex = 1) -> list[memoryview]: ...
    def state_dicts(self) -> list[_Checkpoint]: ...
    @classmethod
    def from_state_dicts(cls, checkpoints: Iterable[_Checkpoint], *,
                         device: _Device = "cpu") -> GLEPopulation: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    @classmethod
    def load(cls, path: str | os.PathLike[str], *, device: _Device = "cpu") -> GLEPopulation: ...

def available_devices() -> tuple[_Device, ...]: ...
def device_count(kind: Literal["cpu", "metal", "cuda", "rocm"]) -> int: ...

def one_hot(labels: Iterable[SupportsIndex], classes: SupportsIndex) -> list[list[float]]: ...
def predicted_labels(rates: memoryview | Sequence[Sequence[float]]) -> list[int]: ...
def accuracy(rates: memoryview | Sequence[Sequence[float]], labels: Iterable[SupportsIndex]) -> float: ...
def top_k_accuracy(rates: memoryview | Sequence[Sequence[float]], labels: Iterable[SupportsIndex],
                   k: SupportsIndex) -> float: ...
def cross_entropy(rates: memoryview | Sequence[Sequence[float]], labels: Iterable[SupportsIndex], *,
                  floor: float = 1e-12) -> float: ...
def confusion_matrix(rates: memoryview | Sequence[Sequence[float]],
                     labels: Iterable[SupportsIndex]) -> list[list[int]]: ...
class _ClassScore(TypedDict):
    precision: float
    recall: float
    f1: float
    support: int

def class_scores(matrix: Sequence[Sequence[SupportsIndex]]) -> list[_ClassScore]: ...
def balanced_accuracy(rates: memoryview | Sequence[Sequence[float]], labels: Iterable[SupportsIndex]) -> float: ...
def roc_auc(rates: memoryview | Sequence[Sequence[float]], labels: Iterable[SupportsIndex]) -> float: ...

_Values = memoryview | Sequence[float] | Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]]
def mean_squared_error(predictions: _Values, targets: _Values) -> float: ...
def mean_absolute_error(predictions: _Values, targets: _Values) -> float: ...
def r2_score(predictions: _Values, targets: _Values) -> float: ...

def step_decay(eta: float, factor: float, every: SupportsIndex) -> Callable[[int], float]: ...
def exponential_decay(eta: float, factor: float) -> Callable[[int], float]: ...
def cosine_decay(eta: float, epochs: SupportsIndex, floor: float = 0.0) -> Callable[[int], float]: ...
def linear_decay(eta: float, epochs: SupportsIndex, floor: float = 0.0) -> Callable[[int], float]: ...
def cosine_restarts(eta: float, period: SupportsIndex, floor: float = 0.0,
                    growth: SupportsIndex = 1) -> Callable[[int], float]: ...
def warmup(schedule: Callable[[int], float], epochs: SupportsIndex) -> Callable[[int], float]: ...
class _PlateauSchedule:
    eta: float
    best: float | None
    waited: int
    def __call__(self, epoch: int) -> float: ...
    def observe(self, loss: float) -> None: ...
def reduce_on_plateau(eta: float, factor: float = 0.5, patience: SupportsIndex = 3, *, floor: float = 0.0,
                      min_delta: float = 0.0) -> _PlateauSchedule: ...

def two_moons(count: SupportsIndex, *, noise: float = 0.1,
              seed: int = 0) -> tuple[list[list[float]], list[int]]: ...
def spirals(count: SupportsIndex, classes: SupportsIndex = 3, *, turns: float = 1.5, noise: float = 0.05,
            seed: int = 0) -> tuple[list[list[float]], list[int]]: ...
def present(samples: Iterable[Iterable[float]], batch: SupportsIndex, steps: SupportsIndex, *,
            drop_last: bool = False) -> memoryview: ...
def sequence_batches(sequences: Iterable[Iterable[float | Iterable[float]]], batch: SupportsIndex, *,
                     drop_last: bool = False) -> list[memoryview]: ...
def mean_rates(rates: memoryview | Sequence[Sequence[Sequence[float]]]) -> list[list[float]]: ...
def final_rates(rates: memoryview | Sequence[Sequence[Sequence[float]]], steps: SupportsIndex,
                count: SupportsIndex | None = None) -> list[list[float]]: ...
def standardize(samples: Iterable[Iterable[float]],
                reference: Iterable[Iterable[float]] | None = None) -> list[list[float]]: ...
def unstandardize(samples: Iterable[Iterable[float]], reference: Iterable[Iterable[float]]) -> list[list[float]]: ...
def rescale(samples: Iterable[Iterable[float]], reference: Iterable[Iterable[float]] | None = None, *,
            low: float = 0.0, high: float = 1.0) -> list[list[float]]: ...
def split(samples: Iterable[object], labels: Iterable[object], fraction: float, *,
          seed: int = 0, stratify: bool = False) -> tuple[list[object], list[object], list[object], list[object]]: ...
def folds(samples: Iterable[object], labels: Iterable[object], count: SupportsIndex, *,
          seed: int = 0,
          stratify: bool = False) -> list[tuple[list[object], list[object], list[object], list[object]]]: ...

_Label = TypeVar("_Label")
@overload
def read_csv(path: str | os.PathLike[str], *, label_column: None, label_type: Callable[[str], object] = ...,
             header: bool = False, delimiter: str = ",") -> tuple[list[list[float]], None]: ...
@overload
def read_csv(path: str | os.PathLike[str], *, label_column: SupportsIndex = -1, header: bool = False,
             delimiter: str = ",") -> tuple[list[list[float]], list[str]]: ...
@overload
def read_csv(path: str | os.PathLike[str], *, label_column: SupportsIndex = -1, label_type: Callable[[str], _Label],
             header: bool = False, delimiter: str = ",") -> tuple[list[list[float]], list[_Label]]: ...
def encode_labels(labels: Iterable[_Label],
                  classes: Iterable[_Label] | None = None) -> tuple[list[int], list[_Label]]: ...

class ActionDecision(NamedTuple):
    action: int
    probabilities: tuple[float, ...]

class ActorCritic:
    def __init__(self, model: MultilayerGLE, actions: SupportsIndex, *, dt: float, tau_m: float, tau_r: float,
                 actor_learning_rate: float, critic_learning_rate: float, gamma: float = 0.99,
                 lambda_actor: float = 0.0, lambda_critic: float = 0.0, record_layer: SupportsIndex = -2,
                 block: SupportsIndex | None = None, environments: SupportsIndex = 1, seed: int = 0,
                 action_features: Callable[[tuple[float, ...], tuple[int, ...]], Iterable[Iterable[float]]]
                 | SupportsIndex | None = None, action_feature_width: SupportsIndex | None = None) -> None: ...
    @property
    def actor_weights(self) -> tuple[tuple[float, ...], ...]: ...
    @property
    def critic_weights(self) -> tuple[float, ...]: ...
    def select_action(self, inputs: Iterable[_Matrix] | Buffer | None = None, *,
                      available_actions: Iterable[SupportsIndex] | None = None,
                      environment: SupportsIndex = 0) -> ActionDecision: ...
    def policy_probabilities(self, hidden: Iterable[float], *, available_actions: Iterable[SupportsIndex] | None = None,
                             effects: Iterable[Iterable[float]] | None = None) -> tuple[float, ...]: ...
    def decision_features(self, *, environment: SupportsIndex = 0) -> tuple[float, ...]: ...
    def report_reward(self, reward: float, next_inputs: Iterable[_Matrix] | Buffer | None = None, *,
                      terminated: bool = False, truncated: bool = False,
                      environment: SupportsIndex = 0) -> float: ...

class SuccessorPredictor:
    def __init__(self, batch: SupportsIndex, observation_width: SupportsIndex, hidden_widths: Iterable[SupportsIndex],
                 actions: SupportsIndex, feature_width: SupportsIndex, *, dt: float, tau_m: float, tau_r: float,
                 seed: int = 0, device: str = "cpu",
                 action_descriptors: Iterable[Iterable[float]] | None = None) -> None: ...
    @property
    def network(self) -> MultilayerGLE: ...
    @property
    def action_descriptors(self) -> tuple[tuple[float, ...], ...] | None: ...
    def reset_state(self) -> None: ...
    def with_batch(self, batch: SupportsIndex, *, device: str | None = None) -> SuccessorPredictor: ...
    def observe(self, observations: Iterable[_Matrix] | Buffer) -> None: ...
    def encode(self, observations: Iterable[_Matrix] | Buffer) -> memoryview: ...
    def predict(self, hidden: _Matrix, *, actions: Iterable[SupportsIndex] | None = None
                ) -> tuple[tuple[float, ...], ...]: ...
    def predict_descriptors(self, hidden: _Matrix, action_descriptors: Iterable[Iterable[float]]
                            ) -> tuple[tuple[float, ...], ...]: ...
    def action_features(self, hidden: _Matrix, actions: Iterable[SupportsIndex]) -> tuple[tuple[float, ...], ...]: ...
    def keep_replay(self, observations: Iterable[_Matrix] | Buffer, actions: Iterable[Iterable[SupportsIndex | None]],
                    next_features: Iterable[_Matrix] | Buffer) -> SuccessorReplay: ...
    def replay_batches(self, replay: SuccessorReplay, batches: Iterable[Iterable[SupportsIndex]] | Buffer) -> ReplayBatches: ...
    def train_replay(self, replay: SuccessorReplay, batches: Iterable[Iterable[SupportsIndex]] | Buffer | ReplayBatches,
                     *, eta: float, optimizer: Literal["adam", "sgd"] = "adam", matrix_precision: str = "single", max_batches: SupportsIndex | None = None) -> tuple[float, ...]: ...
    def train_blocks(self, observations: Iterable[_Matrix] | Buffer,
                     actions: Iterable[Iterable[SupportsIndex | None]], next_features: Iterable[_Matrix] | Buffer,
                     *, block: SupportsIndex, eta: float, optimizer: Literal["adam", "sgd"] = "adam",
                     matrix_precision: str = "single", start: bool = False,
                     checkpoint_steps: SupportsIndex | None = None,
                     temporal_credit: Literal["reverse", "forward"] = "reverse", reset_each_block: bool = False, passes: SupportsIndex = 1) -> float: ...

def build_fingerprint(device: str) -> str: ...

class SuccessorSnapshot(NamedTuple):
    hidden: tuple[float, ...]
    rates: tuple[float, ...]
    source: str

class AdaptiveForecast(NamedTuple):
    features: tuple[float, ...]
    variance: float | None

class SuccessorAdapter:
    def __init__(self, predictor: SuccessorPredictor, *, prior_precision: float = 1.0, observation_variance: float = 0.01,
                 hidden_indices: Iterable[SupportsIndex] | None = None,
                 action_descriptors: Iterable[Iterable[float]] | None = None) -> None: ...
    @property
    def predictor(self) -> SuccessorPredictor: ...
    @property
    def revision(self) -> int: ...
    def capture(self) -> SuccessorSnapshot: ...
    def predict(self, snapshot: SuccessorSnapshot, *, actions: Iterable[SupportsIndex] | None = None,
                uncertainty: bool = True) -> tuple[AdaptiveForecast, ...]: ...
    def uncertainty(self, snapshot: SuccessorSnapshot, *,
                    actions: Iterable[SupportsIndex] | None = None) -> tuple[float, ...]: ...
    def update(self, snapshot: SuccessorSnapshot, executed_action: SupportsIndex, next_features: Iterable[float]) -> None: ...
    def state_dict(self) -> dict[str, object]: ...
    def load_state_dict(self, state: dict[str, object]) -> None: ...

class PlannedSuccessor(NamedTuple):
    actions: tuple[int, ...]
    features: tuple[float, ...]
    predictions: tuple[tuple[float, ...], ...]
    score: float
    terminal: bool
    evaluations: int
    imagined_steps: int

class SuccessorPlanner:
    def __init__(self, predictor: SuccessorPredictor, *, beam_width: SupportsIndex = 4,
                 to_observation: Callable[[tuple[float, ...]], Iterable[float]] | None = None,
                 state_key: Callable[[tuple[float, ...]], Hashable] | None = None,
                 action_descriptors: Iterable[Iterable[float]] | None = None,
                 adapter: SuccessorAdapter | None = None) -> None: ...
    def plan(self, observation: Iterable[float], actions: Iterable[SupportsIndex] |
             Callable[[tuple[float, ...], tuple[int, ...]], Iterable[SupportsIndex]],
             score: Callable[[tuple[float, ...], tuple[int, ...]], float], *, horizon: SupportsIndex,
             terminal: Callable[[tuple[float, ...], tuple[int, ...]], bool] | None = None,
             max_evaluations: SupportsIndex | None = None,
             search: Literal["beam", "graph"] = "beam") -> PlannedSuccessor | None: ...

class ObservationOutcome(NamedTuple):
    observation: tuple[float, ...]
    probability: float
    reward: float = 0.0
    terminal: bool = False

class ObservationBranch(NamedTuple):
    observation: tuple[float, ...]
    probability: float
    posterior: tuple[float, ...]
    terminal: bool
    decision: ContingentDecision | None

class ContingentDecision(NamedTuple):
    action: int
    expected_reward: float
    branches: tuple[ObservationBranch, ...]

    def after(self, observation: Iterable[float], *, terminal: bool = False) -> ObservationBranch | None: ...

class ContingentPlan(NamedTuple):
    decision: ContingentDecision
    completed_depth: int
    evaluations: int
    imagined_steps: int
    distinct_forecasts: int

class ContingentSuccessorPlanner:
    def __init__(self, predictors: Iterable[SuccessorPredictor], *, max_outcomes: SupportsIndex = 4,
                 to_observation: Callable[[int, tuple[float, ...]], Iterable[float]] | None = None) -> None: ...
    def plan(self, observation: Iterable[float], probabilities: Iterable[float],
             actions: Iterable[SupportsIndex] | Callable[[tuple[float, ...]], Iterable[SupportsIndex]],
             outcomes: Callable[[int, int, tuple[float, ...]], Iterable[ObservationOutcome]], *,
             horizon: SupportsIndex, max_evaluations: SupportsIndex, discount: float = 1.0
             ) -> ContingentPlan | None: ...

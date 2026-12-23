"""Saving, copying, inference and epoch loops for a network, on any device."""

from __future__ import annotations

from array import array
from functools import partial
from io import BytesIO
import json
from math import isfinite
from operator import index
import os
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, SupportsIndex, Union, cast

from ._arguments import _check_time_constants, _eta_scale, _plasticity, _step_parameters, _thread_count
from ._held_out_score import HeldOutScore
from ._history import FitHistory, _fit_history, _min_delta, _progress, _sets_best, _waited
from ._layers import _cpu_backend, _model_options, _shuffle_words
from ._owned import at_home

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from typing_extensions import Self, Unpack

    from ._gpu_training._gpu import GPUTraining
    from ._layers import DenseGLE
    from ._network import MultilayerGLE
    from ._types import (Activation, Checkpoint, Device, Dynamics, FilePath, FitPlan, Initialization, LayerOptions,
                         LibraryRule, NetworkFrames, NetworkStep, Floats, PopulationStep, RunSettings, Schedule, Timing,
                         TrainingSettings)
    from .networks._between_passes import BetweenPasses
    from .networks._dense_network import DenseNetwork

    # What a fit has between its passes: the passes, the schedule, the callback, the score, the paths of the checkpoint and
    # of the whole fit, and whether it prints a line for each pass.
    Between = tuple[int, Union[Schedule, None], Union[Callable[[int, Any], object], None],
                    Union[Callable[[Any], Any], HeldOutScore, None], Union[FilePath, None], Union[FilePath, None], bool]

# The methods of a network or a population that a fit goes by.
_FITTED_BY = frozenset({"train", "evaluate", "reset_state", "save", "state_dict", "state_dicts", "load_state_dict",
                        "load_state_dicts"})
# Those that a network answers by where it does not learn.
_RUN_BY = frozenset({"run", "train", "copy"})


def _frames(values: NetworkFrames, batch: int, width: int, name: str) -> tuple[Floats, int]:
    """A sequence of frames as one flat FP32 buffer and its step count."""
    from . import _sequence_buffer
    packed = _sequence_buffer(values, batch, width, name)
    return packed, len(packed) // (batch * width)


def _frame_storage(count: int) -> BytesIO:
    storage = BytesIO()
    storage.seek(count * array("f").itemsize - 1)
    storage.write(b"\0")
    return storage


def _chunk(packed: Floats, first: int, last: int, batch: int, width: int, repeat: int = 1) -> memoryview[float]:
    """Frames first to last of a flat sequence whose frames each count `repeat` times, shaped as `train` takes them.

    Without repetition the chunk is a view of the sequence; with it, a
    new buffer holds only the chunk's frames.
    """
    frame = batch * width
    if repeat == 1:
        return memoryview(packed)[first * frame:last * frame].cast("B").cast("f", (last - first, batch, width))
    # Release the writable export before publishing the immutable snapshot.
    # CPython can then share the same storage with the next training call.
    expanded = _frame_storage((last - first) * frame)
    with expanded.getbuffer().cast("f") as output:
        if not _cpu_backend().repeat_frames(packed, first, last, repeat, frame, output):
            raise ValueError("repeated chunk lies outside the source sequence")
    return memoryview(expanded.getvalue()).cast("f", (last - first, batch, width))


def _repeat(repeat: SupportsIndex) -> int:
    """How many steps each given frame lasts, at least one."""
    repeat = index(repeat)
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    return repeat


def _shuffle_order(blocks: int, seed: int) -> array[int]:
    """One native permutation shared by all inputs and targets in this pass."""
    order = array("Q", [0]) * blocks
    backend, magnitude = _cpu_backend(), abs(seed)
    if magnitude.bit_length() <= 64:
        seeded = backend.epoch_order_from_seed(magnitude, order)
    else:
        seeded = backend.epoch_order_from_words(_shuffle_words(magnitude), order)
    if not seeded:
        raise RuntimeError("invalid shuffle state layout")
    return order


def _shuffled_chunk(inputs: Floats, targets: Floats, order: array[int], first: int, last: int, batch: int,
                    widths: tuple[int, int], hold: int, repeat: int) -> tuple[memoryview[float], memoryview[float]]:
    input_width, output_width = widths
    count = last - first
    frames = _frame_storage(count * batch * input_width)
    wanted = _frame_storage(count * batch * output_width)
    with frames.getbuffer().cast("f") as frame_view, wanted.getbuffer().cast("f") as target_view:
        if not _cpu_backend().shuffled_chunk(inputs, targets, order, hold, repeat, first, last,
                                             batch * input_width, batch * output_width, frame_view, target_view):
            raise ValueError("shuffle order must match the packed blocks")
    return (memoryview(frames.getvalue()).cast("f", (count, batch, input_width)),
            memoryview(wanted.getvalue()).cast("f", (count, batch, output_width)))


def _shuffled_population(inputs: Sequence[Floats], targets: Sequence[Floats], order: array[int], first: int, last: int,
                         batch: int, widths: tuple[int, int], hold: int,
                         repeat: int) -> tuple[memoryview[float], memoryview[float]]:
    """Gather each network directly into its slice of the two packed training buffers."""
    input_width, output_width = widths
    count, networks = last - first, len(inputs)
    source_size, target_size = count * batch * input_width, count * batch * output_width
    frames = _frame_storage(networks * source_size)
    wanted = _frame_storage(networks * target_size)
    gather = _cpu_backend().shuffled_chunk
    with frames.getbuffer().cast("f") as frame_view, wanted.getbuffer().cast("f") as target_view:
        for i, (source, target) in enumerate(zip(inputs, targets)):
            if not gather(source, target, order, hold, repeat, first, last, batch * input_width, batch * output_width,
                          frame_view[i * source_size:(i + 1) * source_size],
                          target_view[i * target_size:(i + 1) * target_size]):
                raise ValueError("shuffle order must match the packed blocks")
    return (memoryview(frames.getvalue()).cast("f", (networks, count, batch, input_width)),
            memoryview(wanted.getvalue()).cast("f", (networks, count, batch, output_width)))


def _fitting_threads(settings: PopulationStep, count: Callable[[SupportsIndex | None], int]) -> int | None:
    """The threads `count` gives a fit's `threads` setting, or None for one it refuses, which `train` then reports."""
    try:
        return count(settings.get("threads"))
    except (TypeError, ValueError, OverflowError):
        return None


def _edges(network: NetworkWorkflow) -> tuple[int, int, int]:
    """The batch, the input width and the output width of a network."""
    first, last = network._layers[0], network._layers[-1]
    return first.batch, first.inputs, last.outputs


def _shape(network: NetworkWorkflow) -> list[tuple[int, int, int, Activation]]:
    """Each layer's batch, widths and activation."""
    return [(layer.batch, layer.inputs, layer.outputs, layer.activation) for layer in network._layers]


class NetworkWorkflow:
    """Adds whole-network conveniences to `MultilayerGLE`.

    Each one builds on `state_dict`, `from_state_dict`, `run` and `train`,
    so it behaves the same on every device.
    """

    if TYPE_CHECKING:
        # What `MultilayerGLE` has besides.
        _layers: tuple[DenseGLE, ...]
        _gpu: GPUTraining | None
        _steps: int
        _adam_steps: int

        def __init__(self, layers: Iterable[DenseGLE], *, device: Device = "cpu") -> None: ...
        @property
        def device(self) -> Device: ...
        def reset_state(self) -> None: ...
        def run(self, inputs: NetworkFrames, signals: NetworkFrames, *, record_layer: SupportsIndex,
                **settings: Unpack[RunSettings]) -> memoryview[float]: ...
        def train(self, inputs: NetworkFrames, targets: NetworkFrames, **settings: Unpack[TrainingSettings]) -> float: ...
        def state_dict(self) -> Checkpoint: ...
        def _checkpoint(self, detach: Callable[[Floats], object]) -> Checkpoint: ...
        @classmethod
        def from_state_dict(cls, checkpoint: Checkpoint, *, device: Device = "cpu") -> Self: ...
        def _replace_cpu_layers(self, other: NetworkWorkflow) -> None: ...
        def _duplicate(self) -> Self | None: ...

    @classmethod
    def from_widths(cls, batch: SupportsIndex, widths: Iterable[SupportsIndex], *, activation: Activation = "tanh",
                    output_activation: Activation = "linear", initialization: Initialization = "glorot", seed: int = 0,
                    device: Device = "cpu", **layer_options: Unpack[LayerOptions]) -> Self:
        """A network whose layers join `widths` in order, each drawn by `DenseGLE.initialized`.

        widths lists the inputs, then each layer's outputs, so (784, 128, 10)
        makes two layers. The hidden layers use `activation` and the last
        one `output_activation`. Layer `position` draws its weights from
        seed + position, and every other keyword reaches each layer.
        """
        from . import DenseGLE
        widths = [index(width) for width in widths]
        if len(widths) < 2:
            raise ValueError("widths must list the inputs and at least one layer's outputs")
        last = len(widths) - 2
        return cls([DenseGLE.initialized(batch, inputs, outputs, initialization=initialization, seed=seed + position,
                                         activation=output_activation if position == last else activation,
                                         **layer_options)
                    for position, (inputs, outputs) in enumerate(zip(widths, widths[1:]))], device=device)

    def __repr__(self) -> str:
        widths = (self._layers[0].inputs, *(layer.outputs for layer in self._layers))
        activations = tuple(layer.activation for layer in self._layers)
        return (f"MultilayerGLE(batch={self._layers[0].batch}, widths={widths}, activations={activations}, "
                f"device={self.device!r})")

    def copy(self, *, device: Device | None = None) -> Self:
        """An independent network with the same parameters and state, on `device` or this one's."""
        from . import _borrowed
        target = self.device if device is None else device
        copied = self._duplicate() if target == "cpu" else None
        if copied is not None:
            return copied
        return type(self).from_state_dict(self._checkpoint(_borrowed), device=target)

    def with_batch(self, batch: SupportsIndex, *, device: Device | None = None) -> Self:
        """A network with this one's parameters for batches of `batch` rows, starting from rest.

        Each row of a batch runs on its own, so a network trained on large
        batches can predict one sample at a time, and the other way round.
        """
        from . import DenseGLE, _borrowed
        from ._descent import _restore_moments
        checkpoint = self._checkpoint(_borrowed)
        layers = [DenseGLE(batch, state["inputs"], state["outputs"], state["weights"], bias=state["bias"],
                           **_model_options(state)) for state in checkpoint["layers"]]
        for position, (layer, state) in enumerate(zip(layers, checkpoint["layers"])):
            _restore_moments(layer, state, position)
        network = type(self)(layers, device=self.device if device is None else device)
        network._steps = checkpoint.get("steps", 0)
        network._adam_steps = checkpoint.get("adam_steps", 0)
        return network

    def with_time_constants(self, *, tau_m: Iterable[Iterable[float] | None] | None = None,
                            tau_r: Iterable[Iterable[float] | None] | None = None, device: Device | None = None) -> Self:
        """An independent network with this one's parameters and state, whose layers keep other time constants.

        tau_m and tau_r each take one entry per layer: None, for a layer
        that takes its time constants from each call, or the layer's own
        constant for each neuron. Leaving either out keeps every layer's
        own. A network trained at one time step, with constants tied to
        that step, can so run at another.
        """
        from . import _borrowed
        checkpoint = self._checkpoint(_borrowed)
        layer_count = len(checkpoint["layers"])
        for name, given in (("tau_m", tau_m), ("tau_r", tau_r)):
            if given is not None:
                try:
                    entries = list(given)
                except TypeError as error:
                    raise TypeError(f"{name} expects one entry per layer") from error
                if len(entries) != layer_count:
                    raise ValueError(f"{name} expects one entry per layer, {layer_count}, received {len(entries)}")
                for entry, constants in zip(checkpoint["layers"], entries):
                    entry[name] = constants
        return type(self).from_state_dict(checkpoint, device=self.device if device is None else device)

    def save(self, path: FilePath) -> None:
        """Write a checkpoint to `path` as JSON, replacing the file only once it is complete."""
        target = Path(path)
        partial = target.with_name(target.name + ".partial")
        partial.write_text(json.dumps(self.state_dict(), allow_nan=False))
        os.replace(partial, target)

    @classmethod
    def load(cls, path: FilePath, *, device: Device = "cpu") -> Self:
        """A network restored from a checkpoint that `save` or `fit` wrote."""
        return cls.from_state_dict(json.loads(Path(path).read_text()), device=device)

    def load_state_dict(self, checkpoint: Checkpoint) -> None:
        """Take the parameters and state of a checkpoint of a network shaped like this one.

        The network stays on its device. Layers read from `layers` before
        the call belong to the replaced state. A successful CPU restore
        drops the network's cached references to those layers.
        """
        restored = type(self).from_state_dict(checkpoint, device=self.device)
        if _shape(restored) != _shape(self):
            raise ValueError("the checkpoint's layers differ from this network's in size or activation")
        if self._gpu is None:
            self._replace_cpu_layers(restored)
        else:
            self._layers, self._gpu = restored._layers, restored._gpu
        self._steps, self._adam_steps = restored._steps, restored._adam_steps

    def set_eta_scale(self, layer: SupportsIndex, scale: float) -> None:
        """Multiply layer `layer`'s learning rate and weight decay by `scale` from now on; 0 freezes it."""
        position = range(len(self._layers))[index(layer)]
        scale = _eta_scale(scale)
        self._layers[position].eta_scale = scale
        if self._gpu is not None:
            self._gpu.set_eta_scale(position, scale)

    def set_plasticity(self, layer: SupportsIndex, shares: float | Iterable[float] | None) -> None:
        """Let layer `layer`'s forward weights and biases take only this share of every step from now on.

        shares is one number for the layer, one for each of its neurons, or
        one for each weight, a row for each neuron, and then each bias. At 0
        nothing moves them: no momentum, weight decay or optimizer. None
        frees them all. The layer's `plasticity` is live, so it can be
        changed in place. CPU only.
        """
        if self.device != "cpu":
            raise ValueError("plasticity runs on the CPU; set_eta_scale() slows or freezes a layer on a GPU")
        own = self._layers[index(layer)]
        own.plasticity = _plasticity(shares, own.outputs, own.inputs)

    def summary(self) -> str:
        """A table of the layers: widths, activation and trained parameters, with their total."""
        lines = [f"{'layer':>5}  {'inputs':>6}  {'outputs':>7}  {'activation':<10}  {'parameters':>10}"]
        from . import _borrowed
        total = 0
        for position, layer in enumerate(self._checkpoint(_borrowed)["layers"]):
            count = len(layer["weights"]) + len(layer["bias"]) + len(layer.get("backward_weights") or ())
            total += count
            activation = layer.get("activation", "linear")
            lines.append(f"{position:>5}  {layer['inputs']:>6}  {layer['outputs']:>7}  {activation:<10}  {count:>10}")
        lines.append(f"{'':>5}  {'':>6}  {'':>7}  {'total':<10}  {total:>10}")
        return "\n".join(lines)

    def predict(self, inputs: NetworkFrames, *, dt: float, tau_m: float, tau_r: float, from_rest: bool = False,
                threads: SupportsIndex | None = None, repeat: SupportsIndex = 1) -> memoryview[float]:
        """The output layer's rates for `inputs`, of shape (steps, batch, outputs).

        The network runs forward on a copy with no error signals and no
        learning, so this network's weights and traces stay as they are.
        With from_rest=True the copy starts from rest instead of from this
        network's current traces. Each input frame lasts `repeat` steps.
        """
        batch, input_width, output_width = _edges(self)
        packed, steps = _frames(inputs, batch, input_width, "inputs")
        repeat = _repeat(repeat)
        native = self._arrays() if steps else None
        if native is not None:
            rates = native.answers(packed, not from_rest, repeat, **self._trial(dt, tau_m, tau_r, threads))
            return rates.cast("B").cast("f", (steps * repeat, batch, output_width)).toreadonly()
        steps *= repeat
        trial = self.copy()
        if from_rest:
            trial.reset_state()
        silence = memoryview(array("f", [0]) * (steps * batch * output_width)).cast("B").cast(
            "f", (steps, batch, output_width))
        return trial.run(_chunk(packed, 0, steps, batch, input_width, repeat), silence, dt=dt, tau_m=tau_m,
                         tau_r=tau_r, eta=0.0, record_layer=-1, threads=threads)

    def evaluate(self, inputs: NetworkFrames, targets: NetworkFrames, *, dt: float, tau_m: float, tau_r: float,
                 from_rest: bool = False, threads: SupportsIndex | None = None, repeat: SupportsIndex = 1) -> float:
        """Mean squared error on targets with learning off, leaving this network unchanged.

        As in training, the errors reach the hidden layers, so this is the
        loss `train` would report with eta=0. It runs on a copy, which
        starts from rest with from_rest=True. Each frame of inputs and
        targets lasts `repeat` steps.
        """
        repeat = _repeat(repeat)
        batch, input_width, output_width = _edges(self)
        packed_inputs, steps = _frames(inputs, batch, input_width, "inputs")
        packed_targets, target_steps = _frames(targets, batch, output_width, "targets")
        if steps != target_steps:
            raise ValueError("inputs and targets must contain the same number of frames")
        native = self._arrays() if steps else None
        if native is not None:
            return native.judged(packed_inputs, packed_targets, not from_rest, repeat, **self._trial(dt, tau_m, tau_r, threads))
        if repeat > 1:
            inputs = _chunk(packed_inputs, 0, steps * repeat, batch, input_width, repeat)
            targets = _chunk(packed_targets, 0, steps * repeat, batch, output_width, repeat)
        trial = self.copy()
        if from_rest:
            trial.reset_state()
        return trial.train(inputs, targets, dt=dt, tau_m=tau_m, tau_r=tau_r, eta=0.0, threads=threads)

    def _arrays(self) -> DenseNetwork | None:
        """The library's own network behind this one, or None where another device or a method of the caller's runs it."""
        from . import MultilayerGLE
        if type(self) is not MultilayerGLE or self._gpu is not None or not _RUN_BY.isdisjoint(vars(self)):
            return None
        return at_home(self).arrays()

    def _trial(self, dt: float, tau_m: float, tau_r: float, threads: SupportsIndex | None) -> LibraryRule:
        """How the library runs the network where it does not learn."""
        _, dt, tau_m, tau_r, _ = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        for layer in self._layers:
            _check_time_constants(layer, dt)
        return {"dt": dt, "tau_m": tau_m, "tau_r": tau_r, "threads": _thread_count(threads)}

    def fit(self, inputs: NetworkFrames, targets: NetworkFrames, *, epochs: SupportsIndex, dt: float, tau_m: float,
            tau_r: float, eta: float, chunk_steps: SupportsIndex | None = None, schedule: Schedule | None = None,
            reset_each_epoch: bool = True, callback: Callable[[int, float], object] | None = None,
            validation: tuple[NetworkFrames, NetworkFrames] | None = None,
            score: Callable[[Self], float] | HeldOutScore | None = None, patience: SupportsIndex | None = None,
            restore_best: bool = False, min_delta: float = 0.0, shuffle: bool = False, hold: SupportsIndex = 1,
            seed: SupportsIndex = 0, verbose: bool = False, checkpoint: FilePath | None = None, resume: FilePath | None = None,
            repeat: SupportsIndex = 1, **settings: Unpack[NetworkStep]) -> FitHistory[float]:
        """Train for `epochs` passes over a sequence and return each pass's mean loss.

        Each pass trains on chunks of chunk_steps frames, all of them by
        default. schedule, when given, maps the pass number from zero to
        that pass's eta, for example `lambda epoch: 0.05 * 0.9 ** epoch`.
        With reset_each_epoch the traces start from rest at every pass and
        the weights carry over. callback(epoch, loss) runs after each pass
        and stops training by returning False. Other keywords reach `train`.

        With shuffle=True every pass takes the sequence in a new order,
        `hold` frames at a time, so the frames `present` holds one batch for
        stay together. The order of pass `epoch` is drawn from
        `random.Random(seed + epoch)`, so a fit repeats. verbose=True prints
        each pass's losses.

        With repeat=n every frame of inputs and targets lasts n steps, so a
        sequence of one frame per batch trains as `present` with n steps
        would, while only one chunk at a time is expanded. hold counts the
        frames given and chunk_steps the steps trained.

        validation, an (inputs, targets) pair, is evaluated from rest after
        each pass. Training stops once the validation loss has not improved
        for `patience` passes, and restore_best=True ends with the weights
        and state of the pass whose validation loss was lowest. The returned
        list is a FitHistory, which also keeps the validation losses.

        score, a function, is called as score(network) after each pass and
        returns a number where higher is better, such as the accuracy on
        held-out data. FitHistory keeps them in `scores`, and with a score,
        patience, restore_best and the best pass follow the score instead of
        the validation loss. A pass counts as a new best only when it beats
        the best pass so far by more than min_delta, so smaller gains run
        out the patience.

        A schedule with an observe(loss) method, such as `reduce_on_plateau`
        returns, hears each pass's validation loss, or its training loss
        without validation data. checkpoint, a path, is saved after each
        pass, or with validation data or a score after each pass that sets
        a new best. `load` reads it.

        resume, a path, keeps the whole fit after each pass. The same call,
        made again on a network of the same shape, goes on from the last
        pass that the file holds and ends as if it had never stopped. More
        `epochs` make it longer. A device may round a fit in another way
        than the one it began on.

        A HeldOutScore as the score is worked out in the library, so Python
        has nothing to do between the passes. A score or a schedule may
        change the network's numbers, but not which parts its layers have.
        """
        epochs = index(epochs)
        if epochs < 0:
            raise ValueError("epochs must not be negative")
        if validation is None and score is None and (patience is not None or restore_best):
            raise ValueError("patience and restore_best need validation data or a score")
        if patience is not None and index(patience) < 1:
            raise ValueError("patience must be at least 1")
        min_delta = _min_delta(min_delta)
        batch, input_width, output_width = _edges(self)
        packed_inputs, steps = _frames(inputs, batch, input_width, "inputs")
        packed_targets, target_steps = _frames(targets, batch, output_width, "targets")
        if steps != target_steps:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        repeat = _repeat(repeat)
        length = steps * repeat if chunk_steps is None else index(chunk_steps)
        if length < 1:
            raise ValueError("chunk_steps must be at least 1")
        hold = index(hold)
        if hold < 1 or steps % hold:
            raise ValueError("hold must be at least 1 and divide the number of frames")
        timing: Dynamics = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}
        if isinstance(score, HeldOutScore):
            score.prepare(None, batch, input_width, output_width)
        between = self._between(epochs, schedule, callback, score, checkpoint, resume, verbose)
        history = self._native_fit(
            packed_inputs, packed_targets, steps * repeat, epochs, schedule, (dt, tau_m, tau_r, eta), validation, settings,
            between=between, patience=index(patience or 0), restore_best=bool(restore_best), min_delta=min_delta,
            chunk_steps=min(length, steps * repeat), repeat=repeat, shuffle=bool(shuffle), hold=hold, seed=index(seed),
            reset_each_epoch=bool(reset_each_epoch))
        best_state = None
        if history is None:
            if resume is not None:
                raise ValueError("resume needs a fit that the library takes")
            history = FitHistory()
        elif between.handed_over:
            best_state = (between.best_states(history) or [None])[0]
        else:
            return history
        if isinstance(score, HeldOutScore):
            score = partial(score.of_network, repeat=repeat, threads=settings.get("threads"), **timing)
        waited, limit = _waited(history), None if patience is None else index(patience)
        observe = getattr(schedule, "observe", None)
        for epoch in range(len(history), 0 if between.ended else epochs):
            if limit is not None and waited >= limit:
                break
            started = perf_counter()
            rate = eta if schedule is None else schedule(epoch)
            if reset_each_epoch:
                self.reset_state()
            order = _shuffle_order(steps // hold, index(seed) + epoch) if shuffle else None
            history.append(self._train_pass(packed_inputs, packed_targets, steps * repeat, length, repeat,
                                            {**settings, "eta": rate, **timing}, order=order, hold=hold))
            if not isfinite(history[-1]):
                raise FloatingPointError(f"the loss became {history[-1]} at epoch {epoch}; lower eta")
            if validation is not None:
                history.validation.append(self.evaluate(*validation, from_rest=True, threads=settings.get("threads"),
                                                        repeat=repeat, **timing))
            if score is not None:
                history.scores.append(float(score(self)))
            if validation is not None or score is not None:
                if _sets_best(history, float, min_delta):
                    history.best_epoch, waited = epoch, 0
                    best_state = self.state_dict() if restore_best else None
                else:
                    waited += 1
            history.seconds.append(perf_counter() - started)
            if observe is not None:
                observe(history.validation[-1] if validation is not None else history[-1])
            if checkpoint is not None and (history.best_epoch == epoch or (validation is None and score is None)):
                self.save(checkpoint)
            if verbose:
                print(_progress(epoch, epochs, history))
            if callback is not None and callback(epoch, history[-1]) is False:
                break
        if best_state is not None:
            self.load_state_dict(best_state)
        return history

    def _between(self, *between: Unpack[Between]) -> BetweenPasses:
        """What a fit does between its passes, as the library's side of it takes it."""
        from .networks._between_passes import BetweenPasses
        return BetweenPasses(*between, scores=lambda given: (float(given(self)),), mean=float, line=_progress, report=print)

    def _native_fit(self, inputs: Floats, targets: Floats, steps: int, epochs: int, schedule: Schedule | None,
                    timing: Timing, validation: tuple[NetworkFrames, NetworkFrames] | None, settings: NetworkStep, *,
                    between: BetweenPasses, **plan: Unpack[FitPlan]) -> FitHistory[float] | None:
        """The history of the passes, taken in one call to the library, or None where Python has to take them."""
        if not self._fits_natively():
            return None
        if validation is not None:
            batch, input_width, output_width = _edges(self)
            given, wanted = validation
            given, count = _frames(given, batch, input_width, "inputs")
            wanted, wanted_count = _frames(wanted, batch, output_width, "targets")
            if count != wanted_count:
                raise ValueError("inputs and targets must contain the same number of frames")
            if count == 0:
                raise ValueError("targets must contain at least one frame")
            validation = given, wanted
        if self._gpu is not None:
            from ._gpu_training._fits import device_fit
            network = cast("MultilayerGLE", self)  # which alone has these methods
            native = device_fit(network, epochs, schedule, plan["seed"], steps, timing, settings)
        else:
            from .networks._native_fit import native_fit
            threads = _fitting_threads(settings, _thread_count)
            network = cast("MultilayerGLE", self)  # which alone has these methods
            native = threads and native_fit(network, lambda: [network], epochs, schedule, plan["seed"], steps, threads,
                                            timing, settings)
        if not native:
            return None
        return _fit_history(native.run(inputs, targets, validation, between=between, **plan))

    def _fits_natively(self) -> bool:
        """Whether the library may take a fit's passes. A network with one of a fit's methods of its own is trained by
        those."""
        from . import MultilayerGLE
        return type(self) is MultilayerGLE and _FITTED_BY.isdisjoint(vars(self))

    def _train_pass(self, inputs: Floats, targets: Floats, steps: int, length: int, repeat: int,
                    settings: TrainingSettings, *, order: array[int] | None = None, hold: int = 1) -> float:
        """Train on a flat sequence in chunks of `length` steps and return the mean loss over its steps."""
        batch, input_width, output_width = _edges(self)
        total = 0.0
        for start in range(0, steps, length):
            stop = min(start + length, steps)
            if order is None:
                frames = _chunk(inputs, start, stop, batch, input_width, repeat)
                wanted = _chunk(targets, start, stop, batch, output_width, repeat)
            else:
                frames, wanted = _shuffled_chunk(inputs, targets, order, start, stop, batch,
                                                 (input_width, output_width), hold, repeat)
            total += self.train(frames, wanted, **settings) * (stop - start)
        return total / steps

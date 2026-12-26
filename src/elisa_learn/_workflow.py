"""Saving, copying, inference and epoch loops for a network, on any device."""

from __future__ import annotations

from array import array
from functools import partial
from io import BytesIO
import json
from operator import index
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, SupportsIndex, Union, cast

from ._arguments import _check_time_constants, _eta_scale, _plasticity, _step_parameters, _thread_count, _time_constants
from ._held_out_score import HeldOutScore
from ._history import FitHistory, _fit_history, _min_delta, _progress
from ._layers import _cpu_backend
from ._library_calls import lend, whole
from ._owned import ADAM_STEPS, STEPS, OwnedNetwork, at_home, made

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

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


def _for_layers(given: Iterable[Iterable[float] | None] | None, layers: tuple[DenseGLE, ...], name: str) -> list[array[float] | None]:
    """Each layer's own time constants of one kind: those given, or else those that it has."""
    if given is None:
        given = [getattr(layer, name) for layer in layers]
    try:
        entries = list(given)
    except TypeError as error:
        raise TypeError(f"{name} expects one entry per layer") from error
    if len(entries) != len(layers):
        raise ValueError(f"{name} expects one entry per layer, {len(layers)}, received {len(entries)}")
    return [None if constants is None else _time_constants(constants, layer.outputs, name)
            for constants, layer in zip(entries, layers)]


def _repeat(repeat: SupportsIndex) -> int:
    """How many steps each given frame lasts, at least one."""
    repeat = index(repeat)
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    return repeat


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
        batch = index(batch)
        if batch < 1:
            raise ValueError("layer dimensions must be positive")
        return self._other("with_batch", whole(batch), device=device)

    def _other(self, change: str, *settings: Any, device: Device | None) -> Self:  # noqa: ANN401 - what ctypes passes as it is
        """The network that the library makes from this one, on `device` or this one's."""
        source = at_home(cast("MultilayerGLE", self if self.device == "cpu" else self.copy(device="cpu")))
        return self._behind(made(change, whole(source.told()), *settings), self.device if device is None else device)

    @classmethod
    def _behind(cls, number: int, device: Device = "cpu") -> Self:
        """The network that a function of the library has just made, on `device`."""
        own = OwnedNetwork.adopted(number)
        network = cls(own._layers, device=device)
        network._steps, network._adam_steps = own.counts[STEPS], own.counts[ADAM_STEPS]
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
        lengths, times = array("Q"), array("f")
        layers = self.layers
        for layer, *own in zip(layers, _for_layers(tau_m, layers, "tau_m"), _for_layers(tau_r, layers, "tau_r")):
            if layer.learns_time_constants and None in own:
                raise ValueError("a layer that learns its time constants needs its own tau_m and tau_r")
            for constants in own:
                lengths.append(0 if constants is None else len(constants))
                times.extend(constants or ())
        return self._other("with_times", *lend(lengths), *lend(times), device=device)

    def save(self, path: FilePath) -> None:
        """Write a checkpoint to `path` as JSON, replacing the file only once it is complete."""
        target = Path(path)
        partial = target.with_name(target.name + ".partial")
        partial.write_text(json.dumps(self.state_dict(), allow_nan=False))
        os.replace(partial, target)

    @classmethod
    def load(cls, path: FilePath, *, device: Device = "cpu") -> Self:
        """A network restored from a checkpoint that `save` or `fit` wrote."""
        from ._library_files import saved_text
        return cls._behind(saved_text(path, listed=False)[0], device)

    def load_state_dict(self, checkpoint: Checkpoint) -> None:
        """Take the parameters and state of a checkpoint of a network shaped like this one.

        The network stays on its device. Layers read from `layers` before
        the call belong to the replaced state. A successful CPU restore
        drops the network's cached references to those layers.
        """
        restored = type(self).from_state_dict(checkpoint, device=self.device)
        if _shape(restored) != _shape(self):
            raise ValueError("the checkpoint's layers differ from this network's in size or activation")
        steps, adam_steps = restored._steps, restored._adam_steps
        if self._gpu is None:
            self._replace_cpu_layers(restored)
        else:
            self._layers, self._gpu = restored._layers, restored._gpu
        self._steps, self._adam_steps = steps, adam_steps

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
        return at_home(cast("MultilayerGLE", self if self._gpu is None else self.copy(device="cpu"))).arrays().table()

    def predict(self, inputs: NetworkFrames, *, dt: float, tau_m: float, tau_r: float, from_rest: bool = False,
                threads: SupportsIndex | None = None, repeat: SupportsIndex = 1) -> memoryview[float]:
        """The output layer's rates for `inputs`, of shape (steps, batch, outputs).

        The network runs forward with no error signals and no learning, from
        its current traces or, with from_rest=True, from rest. Its weights
        and traces stay as they are. Each input frame lasts `repeat` steps.
        """
        batch, input_width, output_width = _edges(self)
        packed, steps = _frames(inputs, batch, input_width, "inputs")
        repeat = _repeat(repeat)
        native = self._arrays() if steps else None
        if native is not None:
            rates = native.answers(packed, not from_rest, repeat, **self._trial(dt, tau_m, tau_r, threads))
            return rates.cast("B").cast("f", (steps * repeat, batch, output_width)).toreadonly()
        if steps and self._on_a_gpu():
            time = self._time(dt, tau_m, tau_r)
            rates = self._gpu.answers(packed, not from_rest, repeat, **time)  # type: ignore[union-attr]  # it has one
            return rates.cast("B").cast("f", (steps * repeat, batch, output_width))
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
        loss `train` would report with eta=0, from the current traces or,
        with from_rest=True, from rest. Each frame of inputs and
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
        if steps and self._on_a_gpu():
            time = self._time(dt, tau_m, tau_r)
            return self._gpu.judged(  # type: ignore[union-attr]  # it has one
                packed_inputs, packed_targets, not from_rest, repeat, **time)[0]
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
        return {**self._time(dt, tau_m, tau_r), "threads": _thread_count(threads)}

    def _on_a_gpu(self) -> bool:
        """Whether the network is on a GPU and no method of the caller's runs it."""
        from . import MultilayerGLE
        return self._gpu is not None and type(self) is MultilayerGLE and _RUN_BY.isdisjoint(vars(self))

    def _time(self, dt: float, tau_m: float, tau_r: float) -> Dynamics:
        """The step and the time constants, checked."""
        _, dt, tau_m, tau_r, _ = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        for layer in self._layers:
            _check_time_constants(layer, dt)
        return {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}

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
        plan: FitPlan = {
            "patience": index(patience or 0), "restore_best": bool(restore_best), "min_delta": min_delta,
            "chunk_steps": min(length, steps * repeat), "repeat": repeat, "shuffle": bool(shuffle), "hold": hold,
            "seed": index(seed), "reset_each_epoch": bool(reset_each_epoch)}
        history = self._native_fit(
            packed_inputs, packed_targets, steps * repeat, epochs, schedule, (dt, tau_m, tau_r, eta), validation, settings,
            between=between, **plan)
        best_state = None
        if history is None:
            if resume is not None:
                from .networks._native_fit import unkept
                raise unkept(cast("MultilayerGLE", self), self._layers, epochs, schedule, steps * repeat, (dt, tau_m, tau_r, eta),
                             settings)
            history = FitHistory()
        elif between.handed_over:
            best_state = (between.best_states(history) or [None])[0]
        else:
            return history
        if not epochs:
            return history
        threads = settings.get("threads")
        if isinstance(score, HeldOutScore):
            between.score = partial(score.of_network, repeat=repeat, threads=threads, **timing)
        from .networks._learner_fit import LearnerFit
        LearnerFit(
            (None, batch, input_width, output_width), 1, eta,
            train=lambda frames, wanted, rate: (self.train(frames, wanted, **{**settings, "eta": rate, **timing}),),
            examine=None if validation is None else lambda: (
                self.evaluate(*validation, from_rest=True, threads=threads, repeat=repeat, **timing),),
            rest=self.reset_state if reset_each_epoch else None, kept=self.state_dict, restore=self.load_state_dict,
            save=self.save, between=between, best=best_state,
        ).run(packed_inputs, packed_targets, history, len(history) if between.ended else epochs, **plan)
        return history

    def _held_out(self, lessons: tuple[NetworkFrames, NetworkFrames]) -> tuple[Floats, Floats]:
        """Inputs and targets of as many frames, at least one, as two flat buffers."""
        (inputs, targets), (batch, input_width, output_width) = lessons, _edges(self)
        given, count = _frames(inputs, batch, input_width, "inputs")
        wanted, wanted_count = _frames(targets, batch, output_width, "targets")
        if count != wanted_count:
            raise ValueError("inputs and targets must contain the same number of frames")
        if count == 0:
            raise ValueError("targets must contain at least one frame")
        return given, wanted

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
            from .networks._between_passes import held_out
            validation, between.read_again = held_out(partial(self._held_out, validation))
        if self._gpu is not None:
            from ._gpu_training._fits import device_fit
            network = cast("MultilayerGLE", self)  # which alone has these methods
            native = device_fit(network, epochs, schedule, plan["seed"], steps, timing, settings)
        else:
            from .networks._native_fit import native_fit
            threads = _fitting_threads(settings, _thread_count)
            network = cast("MultilayerGLE", self)  # which alone has these methods
            native = threads and native_fit(network, epochs, schedule, plan["seed"], steps, threads,
                                            timing, settings)
        if not native:
            return None
        return _fit_history(native.run(inputs, targets, validation, between=between, **plan))

    def _fits_natively(self) -> bool:
        """Whether the library may take a fit's passes. A network with one of a fit's methods of its own is trained by
        those."""
        from . import MultilayerGLE
        return type(self) is MultilayerGLE and _FITTED_BY.isdisjoint(vars(self))

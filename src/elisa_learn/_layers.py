"""Dense FP32 latent-equilibrium layers and the buffers they share with the backends."""

from __future__ import annotations

import sys
from array import array
from itertools import count
from operator import attrgetter, index
from types import SimpleNamespace
from typing import TYPE_CHECKING, SupportsIndex, overload
from weakref import ref

from ._callers import Uncopied
from ._arguments import (_ZERO, _buffer, _check_time_constants, _eta_scale, _matrix, _plasticity, _step_parameters,
                         _time_constants)
from ._initialization import InitializedLayer
from ._live import LiveValues, as_view

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from weakref import ReferenceType

    from typing_extensions import Self, Unpack

    from ._network import MultilayerGLE
    from ._types import (Activation, Dynamics, Floats, LayerModel, LayerParts, LayerRecord,
                         LayerState, Matrix, ModelOptions, NetworkFrames, StateBuffers)

_STATE_FIELDS = ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback")
_STATE = attrgetter(*_STATE_FIELDS)
# The parts that no layer can do without, and those that are zero until a network descends with them.
_REQUIRED, _MOMENTS_KEPT = (*_STATE_FIELDS, "error_slope", "aligned_weights", "time_state", "time_moments"), ("velocity", "second_moment")
# The activations a layer can use, in the order the CPU backend numbers them.
_ACTIVATIONS = ("linear", "tanh", "logistic", "relu", "softmax", "leaky_relu", "elu", "softplus")


# The CPU backend, once something has asked for it.
_cpu = None


def _cpu_backend():  # noqa: ANN202 - a checker finds the module itself, whose stub types every call
    global _cpu
    if _cpu is None:
        try:
            from . import _cpu as backend
        except ImportError as error:
            raise RuntimeError("unable to load the CPU backend; build it with make") from error
        _cpu = backend
    return _cpu


def _shuffle_words(magnitude: int) -> array[int]:
    words = array("I", magnitude.to_bytes(4 * ((magnitude.bit_length() + 31) // 32), "little"))
    if sys.byteorder != "little":
        words.byteswap()
    return words


# Every change to any layer's settings or buffers takes the next number, and _latest_change holds the last one taken.
_CHANGES, _latest_change = count(1), [0]


class DenseGLE(Uncopied, InitializedLayer):
    """One GLE layer with persistent FP32 state.

    Weights have shape (outputs, inputs) and bias has length outputs.
    The constructor copies both so each layer owns its parameters.

    A plain layer is linear, takes its time constants from each call, and
    sends errors to its inputs through its transposed weights. activation
    names another rate function: "tanh", "logistic", "relu", "leaky_relu",
    "elu", "softplus", or "softmax" for a last layer trained on targets. tau_m and tau_r give each neuron
    its own membrane and prospective time constant. backward_weights, of
    shape (inputs, outputs), carry the errors instead of the transposed
    weights, and learn to follow them when a call sets eta_backward.
    aligned_weights, of the same shape, are what Phaseless Alignment
    Learning aligns to the forward weights; they start as a copy of the
    backward weights unless given. eta_scale multiplies the learning rate
    and the weight decay of the layer's forward weights and bias; 0 freezes
    them. A layer trained with momentum keeps a velocity for each forward
    weight and bias in `velocity`, the weights' first; it is empty until then.
    Under Adam the velocities are the first moments, and `second_moment`
    holds the second moments in the same order.

    learns_time_constants=True lets a call's eta_tau move the layer's own
    tau_m and tau_r, which it then requires, toward a lower loss. The layer
    keeps what that learning needs in `time_state`, for each sample and
    neuron, and in `time_moments`, for each neuron; both are None otherwise.

    plasticity is the share of every step that the forward weights and
    biases take, as MultilayerGLE.set_plasticity() describes; empty where
    all of them take whole steps.
    """

    _own_copy = "copy.deepcopy"

    batch: int
    inputs: int
    outputs: int
    weights: Floats
    bias: Floats
    soma: Floats
    error_state: Floats
    rates: Floats
    errors: Floats
    feedback: Floats
    activation: Activation
    tau_m: Floats | None
    tau_r: Floats | None
    backward_weights: Floats | None
    error_slope: Floats | None
    aligned_weights: Floats | None
    eta_scale: float
    plasticity: Floats
    velocity: Floats
    second_moment: Floats
    time_state: Floats | None
    time_moments: Floats | None
    _revision: int
    _binding_owners: tuple[ReferenceType[MultilayerGLE], ...]

    __slots__ = ("_revision", "_binding_owners")

    def __init__(self, batch: SupportsIndex, inputs: SupportsIndex, outputs: SupportsIndex, weights: Matrix, *,
                 bias: Iterable[float] | None = None, activation: Activation = "linear",
                 tau_m: Iterable[float] | None = None, tau_r: Iterable[float] | None = None,
                 backward_weights: Matrix | None = None, aligned_weights: Matrix | None = None, eta_scale: float = 1.0,
                 learns_time_constants: bool = False, plasticity: float | Iterable[float] | None = None) -> None:
        batch, inputs, outputs = map(index, (batch, inputs, outputs))
        if min(batch, inputs, outputs) < 1:
            raise ValueError("layer dimensions must be positive")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; choose one of {', '.join(_ACTIVATIONS)}")
        weights = _matrix(weights, outputs, inputs, "weights")
        eta_scale = _eta_scale(eta_scale)
        tau_m = None if tau_m is None else _time_constants(tau_m, outputs, "tau_m")
        tau_r = None if tau_r is None else _time_constants(tau_r, outputs, "tau_r")
        if backward_weights is not None:
            backward_weights = array("f", _matrix(backward_weights, inputs, outputs, "backward_weights"))
            aligned_weights = (array("f", backward_weights) if aligned_weights is None
                               else array("f", _matrix(aligned_weights, inputs, outputs, "aligned_weights")))
        elif aligned_weights is not None:
            raise ValueError("aligned_weights belong to a layer with backward_weights")
        if learns_time_constants and (tau_m is None or tau_r is None):
            raise ValueError("a layer that learns its time constants needs its own tau_m and tau_r")
        size = batch * outputs
        # Publish the validated initial state as one binding revision.
        self.__dict__.update(
            batch=batch, inputs=inputs, outputs=outputs, weights=weights, activation=activation,
            eta_scale=eta_scale, tau_m=tau_m, tau_r=tau_r, backward_weights=backward_weights,
            aligned_weights=aligned_weights, error_slope=None if backward_weights is None else _ZERO * size,
            time_state=_ZERO * (_TIME_STATE_PARTS * size) if learns_time_constants else None,
            time_moments=_ZERO * (_TIME_MOMENT_PARTS * outputs) if learns_time_constants else None,
            bias=_ZERO * outputs if bias is None else _buffer(bias, outputs, "bias"),
            soma=_ZERO * size, error_state=_ZERO * size, rates=_ZERO * size, errors=_ZERO * size,
            feedback=_ZERO * (batch * inputs), velocity=array("f"), second_moment=array("f"),
            plasticity=_plasticity(plasticity, outputs, inputs))
        self._bindings_changed()

    def __setattr__(self, name: str, value: object) -> None:
        views = self.__dict__.get("_packed_views")
        view = None if views is None else views.get(name)
        if view is not None and view is not value:
            if self._written(name, view, value):
                return
            del views[name]  # type: ignore[union-attr]  # it holds the view
        object.__setattr__(self, name, value)
        self._bindings_changed()

    def _written(self, name: str, view: LiveValues, value: object) -> bool:
        """Copy an assigned buffer into the memory of the layer's network. False means that the layer gives up the part."""
        if value is None or (isinstance(value, (array, memoryview, LiveValues)) and not len(value)):  # type: ignore[arg-type]  # both have one
            if name in _MOMENTS_KEPT:
                view[:] = _ZERO * len(view)
                return True
            if name in _REQUIRED:
                raise ValueError(f"{name} belongs to every layer and cannot be empty")
            return False
        try:
            given = as_view(value)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
        except TypeError:
            raise ValueError(f"{name} takes a buffer of FP32 values, such as array('f', values)") from None
        if given.format != "f" or not given.c_contiguous:
            raise ValueError(f"{name} takes contiguous FP32 values, not a buffer of format {given.format!r}")
        flat = given.cast("B").cast("f") if given.ndim != 1 else given
        if len(flat) != len(view):
            raise ValueError(f"{name} expects {len(view)} values, received {len(flat)}: a layer keeps its shape, "
                             "so make a new DenseGLE for another one")
        view[:] = flat
        return True

    def _drop_moments(self, names: Sequence[str]) -> None:
        """Keep these moments no more, as a layer that never had them. Its network then moves into memory of another size."""
        views = self.__dict__.get("_packed_views", {})
        self.__dict__["_packed_views"] = dict(filter(lambda view: view[0] not in names, views.items()))
        self.__dict__.update(zip(names, map(array, "ff")))
        self._bindings_changed()

    def _install_packed_views(self, views: Mapping[str, LiveValues]) -> None:
        """Show memory of a native owner's in place of buffers."""
        self.__dict__.update(views, _packed_views={**self.__dict__.get("_packed_views", {}), **views})
        self._bindings_changed()

    def _owns_packed_view(self, name: str, value: object) -> bool:
        views = self.__dict__.get("_packed_views")
        return isinstance(value, LiveValues) and views is not None and views.get(name) is value

    def _home_network(self) -> MultilayerGLE | None:
        """The network that the layer belongs to, if it is still there."""
        home = self.__dict__.get("_home")
        return None if home is None else home()

    def _lies_in_memory(self) -> bool:
        """Whether all the layer's buffers are views of a native owner's memory, which keeps its size."""
        views = self.__dict__.get("_packed_views", {})
        return all(name in views for name in (*_STATE_FIELDS, *_MODEL_PARTS)
                   if (part := getattr(self, name)) is not None and len(part))

    def _slot_values(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in DenseGLE.__slots__ if hasattr(self, name)}

    def _sharing(self) -> Self:
        """A layer that shares this one's buffers until it gets a network's own."""
        layer = type(self).__new__(type(self))
        layer.__dict__.update(self.__dict__)
        if "_packed_views" in layer.__dict__:
            layer.__dict__["_packed_views"] = dict(self.__dict__["_packed_views"])
        layer.__dict__.pop("_home", None)
        for name, value in self._slot_values().items():
            object.__setattr__(layer, name, value)
        return layer

    def __getstate__(self) -> tuple[dict[str, object], dict[str, object]]:
        """What a deep or pickled copy keeps. Buffers lent by a native owner become arrays of the copy's own."""
        state = dict(self.__dict__)
        state.pop("_home", None)
        state.update((name, array("f", view)) for name, view in state.pop("_packed_views", {}).items())
        return state, self._slot_values()

    def _watch_network_bindings(self, network: MultilayerGLE) -> None:
        owner = ref(network)
        owners = tuple(active for active in getattr(self, "_binding_owners", ()) if active() is not None)
        object.__setattr__(self, "_binding_owners", owners if owner in owners else (*owners, owner))

    def _unwatch_network_bindings(self, network: MultilayerGLE) -> None:
        owners = tuple(active for active in getattr(self, "_binding_owners", ())
                       if (owner := active()) is not None and owner is not network)
        object.__setattr__(self, "_binding_owners", owners)

    def _bindings_changed(self) -> None:
        change = next(_CHANGES)
        object.__setattr__(self, "_revision", change)
        for owner in getattr(self, "_binding_owners", ()):
            network = owner()
            if network is not None:
                network._publish_expert_binding_change(change)
        _latest_change[0] = change

    def __repr__(self) -> str:
        return (f"DenseGLE(batch={self.batch}, inputs={self.inputs}, outputs={self.outputs}, "
                f"activation={self.activation!r})")

    @property
    def is_plain(self) -> bool:
        """Whether the layer is linear, shares the call's time constants, and has no backward weights."""
        return (self.activation == "linear" and self.tau_m is None and self.tau_r is None
                and self.backward_weights is None)

    @property
    def learns_time_constants(self) -> bool:
        """Whether a call's eta_tau moves the layer's time constants."""
        return self.time_state is not None

    def _model(self, dt: float, eta_tau: float = 0.0) -> LayerModel:
        """What sets the layer apart from a plain one, as the CPU backend takes it."""
        empty = array("f")
        _check_time_constants(self, dt)
        state, moments = self.time_state, self.time_moments
        return {"activation": _ACTIVATIONS.index(self.activation),
                "tau_m": empty if self.tau_m is None else self.tau_m,
                "tau_r": empty if self.tau_r is None else self.tau_r,
                "backward": empty if self.backward_weights is None else self.backward_weights,
                "error_slope": empty if self.error_slope is None else self.error_slope,
                "aligned": empty if self.aligned_weights is None else self.aligned_weights,
                "time_rate": 0.0 if state is None else eta_tau,
                "time_state": empty if state is None else state,
                "time_moments": empty if state is None or moments is None else moments}

    @property
    def rates_view(self) -> memoryview[float]:
        """Live, read-only FP32 matrix of shape (batch, outputs)."""
        shape = self.batch, self.outputs
        return memoryview(self.rates).cast("B").cast("f", shape).toreadonly()  # type: ignore[return-value]  # FP32, as cast

    @property
    def feedback_view(self) -> memoryview[float]:
        """Live, read-only FP32 matrix of shape (batch, inputs)."""
        shape = self.batch, self.inputs
        return memoryview(self.feedback).cast("B").cast("f", shape).toreadonly()  # type: ignore[return-value]  # FP32, as cast

    def reset_state(self) -> None:
        """Start a new trajectory with the current weights and bias."""
        backend = globals().get("_cpu")
        for field in (self.soma, self.error_state, self.rates, self.errors, self.feedback, self.error_slope,
                      self.time_state):
            if field is None:
                continue
            if backend is None:
                field[:] = _ZERO * len(field)
            else:
                backend.fill_values(field, 0.0)

    def _state_sizes(self) -> tuple[int, ...]:
        rows = self.batch * self.outputs
        return self.inputs * self.outputs, self.outputs, rows, rows, rows, rows, self.batch * self.inputs

    def _state_buffers(self, seen: set[int] | None = None, position: int | None = None) -> StateBuffers:
        """Use one identity set for the entire chain when validating a network."""
        state = _STATE(self)
        if seen is None:
            seen = set()
        sizes = self._state_sizes()
        for name, buffer, size in zip(_STATE_FIELDS, state, sizes):
            if (type(buffer) is not array or buffer.typecode != "f") and not self._owns_packed_view(name, buffer):
                raise ValueError("state buffers must be independent FP32 arrays")
            if len(buffer) != size:
                if position is None:
                    raise ValueError("state buffers must match the layer dimensions")
                raise ValueError(f"layers[{position}].{name} expects {size} values, received {len(buffer)}")
            identity = id(buffer)
            if identity in seen:
                if position is not None and sum(other is buffer for other in state) == 1:
                    raise ValueError(f"layers[{position}].{name} must have independent storage")
                raise ValueError("state buffers must be independent FP32 arrays")
            seen.add(identity)
        return state

    def advance(self, inputs: Matrix, signals: Matrix, *, steps: SupportsIndex = 1, dt: float, tau_m: float,
                tau_r: float, eta: float) -> None:
        """Advance with fixed inputs and incoming errors. Eta is the SGD gain per step.

        Inputs have shape (batch, inputs) and signals have shape (batch, outputs).
        Pass flat numeric iterables or two-dimensional native FP32 buffers.
        Contiguous FP32 views backed by independent Python arrays can be borrowed
        for this call. Inputs sharing layer state are snapshotted before stepping.
        """
        steps, dt, tau_m, tau_r, eta = _step_parameters(steps, dt, tau_m, tau_r, eta)
        if len(self.plasticity):
            raise ValueError("a layer with plasticity gates learns in a MultilayerGLE")
        b, i, o = self.batch, self.inputs, self.outputs
        state = self._state_buffers()
        input_values = _matrix(inputs, b, i, "inputs", state=state, borrow=True)
        signal_values = _matrix(signals, b, o, "signals", state=state, borrow=True)
        if not _cpu_backend().advance(*state, input_values, signal_values,
                            b, i, o, steps, dt, tau_m, tau_r, eta * self.eta_scale):
            raise ValueError("state buffers must match the layer dimensions")


def _sequence_buffer(values: NetworkFrames, rows: int, columns: int, name: str, *, borrow: bool = False) -> Floats:
    """Normalize matrices to native FP32. Only synchronous readers may borrow mutable storage."""
    view = None
    if type(values) is not list and type(values) is not tuple:
        try:
            view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
        except TypeError:
            pass
    if view is not None and view.ndim == 3:
        if view.shape[1:] != (rows, columns):  # type: ignore[index]  # every view has a shape
            raise ValueError(f"{name} expects shape (steps, {rows}, {columns}), received {view.shape}")
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}; convert to float32")
        if not view.nbytes:
            return array("f")
        if view.c_contiguous and (borrow or type(view.obj) is bytes):
            return view.cast("B").cast("f")
        packed = array("f")
        packed.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
        return packed

    packed = array("f")
    frame_size = rows * columns
    shapes = ((frame_size,), (rows, columns))
    extend = packed.extend
    for frame in values:  # type: ignore[union-attr]  # a buffer without an iterator is refused as Python says it
        if type(frame) is array and frame.typecode == "f" and len(frame) == frame_size:
            extend(frame)
            continue
        if (type(frame) is memoryview and frame.format == "f" and frame.c_contiguous
                and frame.shape in shapes):
            matrix = frame
        else:
            position = len(packed) // frame_size if frame_size else 0
            matrix = _matrix(frame, rows, columns, f"{name}[{position}]", borrow=True)
        if isinstance(matrix, memoryview):
            packed.frombytes(matrix.cast("B"))
        else:
            extend(matrix)
        # Snapshot and release before the iterator reuses or resizes its buffer.
        del matrix, frame
    return packed


@overload
def _frozen_rates(model: MultilayerGLE, inputs: NetworkFrames, record_layer: None, **timing: Unpack[Dynamics]) -> None: ...
@overload
def _frozen_rates(model: MultilayerGLE, inputs: NetworkFrames, record_layer: SupportsIndex,
                  **timing: Unpack[Dynamics]) -> memoryview[float]: ...
def _frozen_rates(model: MultilayerGLE, inputs: NetworkFrames, record_layer: SupportsIndex | None,
                  **timing: Unpack[Dynamics]) -> memoryview[float] | None:
    """Record a layer with silent signals and bulk-packed inputs."""
    first, last = model._layers[0], model._layers[-1]
    frames = _sequence_buffer(inputs, first.batch, first.inputs, "inputs")
    steps = len(frames) // (first.batch * first.inputs)
    if not steps:
        raise ValueError("inputs must contain at least one frame")
    # Immutable backing lets run borrow both packed buffers without revisiting
    # their frames in Python.
    storage = frames.cast("B") if isinstance(frames, memoryview) else memoryview(frames.tobytes())
    frames = storage.cast("f", (steps, first.batch, first.inputs))
    silence = memoryview(bytes(4 * steps * first.batch * last.outputs)).cast(
        "f", (steps, first.batch, last.outputs))
    return model.run(frames, silence, eta=0.0, record_layer=record_layer, **timing)


def _templates(layers: Iterable[DenseGLE]) -> tuple[DenseGLE, ...]:
    """What the host keeps of layers whose state a GPU holds: their shapes and what never changes."""
    return tuple(SimpleNamespace(batch=layer.batch, inputs=layer.inputs, outputs=layer.outputs, activation=layer.activation,
                                 tau_m=layer.tau_m, tau_r=layer.tau_r, eta_scale=layer.eta_scale)
                 for layer in layers)  # type: ignore[misc]  # they stand in for the layers


_MODEL_FIELDS = ("activation", "tau_m", "tau_r", "backward_weights", "aligned_weights", "eta_scale",
                 "learns_time_constants", "plasticity")
# How many values a layer that learns its time constants keeps for each sample and neuron, and for each neuron.
_TIME_STATE_PARTS, _TIME_MOMENT_PARTS = 5, 6
# The parts of a layer's state that only some layers have, in the order checkpoints list them.
_MODEL_PARTS = ("tau_m", "tau_r", "backward_weights", "error_slope", "aligned_weights", "velocity", "second_moment",
                "time_state", "time_moments", "plasticity")


def _model_options(state: LayerState) -> ModelOptions:
    """What a checkpoint entry says of its layer's model, by the names that the constructor takes."""
    return {name: state[name] for name in _MODEL_FIELDS if name in state}  # type: ignore  # both have a field for each name


def _borrowed(buffer: Floats) -> Floats:
    """The buffer itself, for a checkpoint that a constructor, which copies every buffer, takes at once."""
    return buffer


def _layer_checkpoint(layer: DenseGLE, parts: LayerParts, detach: Callable[[Floats], object] = list) -> LayerState:
    """One layer's checkpoint entry from its buffers followed by its model parts, None where absent.

    detach turns each buffer into the entry's value: a list, the entry's
    own copy, for a checkpoint that may be kept or written out, or
    `_borrowed` for one that only builds another network.
    """
    entry: dict[str, object] = {"batch": layer.batch, "inputs": layer.inputs, "outputs": layer.outputs,
             **{name: detach(buffer) for name, buffer in zip(_STATE_FIELDS, parts) if buffer is not None}}
    model = dict(zip(_MODEL_PARTS, parts[len(_STATE_FIELDS):]))
    # A plain layer adds nothing, so its checkpoint reads the same as before layers had models.
    if layer.activation != "linear" or any(part is not None for part in model.values()):
        entry["activation"] = layer.activation
        entry.update((name, detach(part)) for name, part in model.items() if part is not None)
    if layer.eta_scale != 1.0:
        entry["eta_scale"] = layer.eta_scale
    if model["time_state"] is not None:
        entry["learns_time_constants"] = True
    return entry  # type: ignore[return-value]  # built by the names of LayerState


def _record(layer: DenseGLE, state: tuple[Floats, ...]) -> LayerRecord:
    """A CPU layer's buffers, learning-rate scale and moments, as the CPU backend takes them."""
    weights, bias, soma, error_state, rates, errors, feedback = state
    return {"weights": weights, "bias": bias, "soma": soma, "error_state": error_state,
            "rates": rates, "errors": errors, "feedback": feedback, "eta_scale": layer.eta_scale,
            "velocity": layer.velocity, "second_moment": layer.second_moment, "plasticity": layer.plasticity}


def _model_part(layer: DenseGLE, name: str) -> Floats | None:
    """A layer's part `name` of _MODEL_PARTS, or None where it has none, as moments have until used."""
    part = getattr(layer, name)
    return None if part is None or not len(part) else part


def _host_parts(layer: DenseGLE, state: tuple[Floats, ...]) -> LayerParts:
    """A CPU layer's buffers followed by its model parts."""
    return (*state, *(_model_part(layer, name) for name in _MODEL_PARTS))

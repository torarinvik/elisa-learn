"""Online residual prediction over frozen EVLE activity and action features."""

from __future__ import annotations

import os
from array import array
from collections.abc import Iterable, Iterator, Mapping, Sequence
from ctypes import POINTER, c_char_p, c_double, c_int32, c_size_t, c_uint64
from functools import lru_cache
from hashlib import sha256
from itertools import repeat
from math import isfinite
from operator import index
from struct import Struct
from threading import RLock
from typing import TYPE_CHECKING, Any, Final, NamedTuple, SupportsIndex

from .. import _library_binding
from .._layers import _cpu_backend
from ._successor import _action_coefficients

if TYPE_CHECKING:
    from ._successor import SuccessorPredictor

_EMPTY: Final = array("d")
# Where the library counts what `corrections.elisa` describes, and the statuses it answers.
_ROOM, _HEADS, _REVISION, _LISTS = 5, 6, 7, 8
_NONFINITE, _FULL, _NO_ACTION = 2, 23, 24
_CORRECTION: Final = (POINTER(c_uint64), c_size_t, POINTER(c_double), c_size_t)
# The calls that take a path go through the library. The others are also in the module, which costs less for each call.
_FILES: Final = {
    "save": (*_CORRECTION, c_char_p),
    "saved": (c_char_p, POINTER(c_uint64), c_size_t),
    "load": (*_CORRECTION, c_char_p),
}


@lru_cache(maxsize=1)
def _files() -> dict[str, Any]:
    return _library_binding.functions("correction_", _FILES, c_int32)


class SuccessorSnapshot(NamedTuple):
    """Activity and baseline readout captured at the time of a real decision."""

    hidden: tuple[float, ...]
    rates: tuple[float, ...]
    source: str


class AdaptiveForecast(NamedTuple):
    """Predicted successor features and optional epistemic variance per feature."""

    features: tuple[float, ...]
    variance: float | None


def _checked(status: int) -> None:
    if status == _NONFINITE:
        raise FloatingPointError("the successor's activity, evidence or forecast exceeded the finite range")
    if status == _NO_ACTION:
        raise ValueError("action index is outside the adapter's catalog")
    if status:
        raise ValueError(f"successor adaptation: {_library_binding.explained(status)}")


class _Shape(NamedTuple):
    """What `elisa_learn_correction_describe` takes before the room for heads."""

    hidden: int
    selected: array[int]
    coefficients: int
    actions: int
    features: int


class _Correction:
    """The two arrays of a native correction, which `corrections.elisa` describes."""

    __slots__ = ("_heads", "counts", "shape", "values")

    def __init__(self, shape: _Shape, room: int = 1) -> None:
        backend = _cpu_backend()
        owners = 1 if shape.coefficients else shape.actions
        self.shape = shape
        self.counts = array("Q", bytes(8 * backend.correction_counts(len(shape.selected), owners, room)))
        _checked(backend.correction_describe(self.counts, *shape, room))
        self.values = array("d", bytes(8 * backend.correction_values(self.counts)))
        self._heads: tuple[int, int, int, Any] | None = None

    def begin(self, precision: float, noise: float, catalog: array[float]) -> _Correction:
        _checked(_cpu_backend().correction_begin(self.counts, self.values, precision, noise, catalog))
        return self

    def forecast(self, hidden: array[float], rates: array[float], actions: array[int], means: array[float],
                 variances: array[float]) -> None:
        backend = _cpu_backend()
        predict = backend.correction_predict if hidden.typecode == "f" else backend.correction_predict_wide
        status = predict(self.counts, self.values, hidden, rates, actions, means, variances)
        if status:
            _checked(status)

    def forecast_one(self, hidden: array[float], rates: array[float], action: int, means: array[float],
                     variance: array[float]) -> None:
        if hidden.typecode == "f":
            hidden, rates = array("d", hidden), array("d", rates)
        status = _cpu_backend().correction_predict_one(self.counts, self.values, hidden, rates, action, means, variance)
        if status:
            _checked(status)

    def update(self, hidden: array[float], rates: array[float], action: int, target: array[float]) -> None:
        backend = _cpu_backend()
        learn = backend.correction_update if hidden.typecode == "f" else backend.correction_update_wide
        status = learn(self.counts, self.values, hidden, rates, action, target)
        if status == _FULL:
            self._grow()
            status = learn(self.counts, self.values, hidden, rates, action, target)
        if status:
            _checked(status)

    def _grow(self) -> None:
        """Move to arrays with room for twice as many heads, at most one for each action."""
        larger = _Correction(self.shape, min(2 * self.counts[_ROOM], self.shape.actions))
        _checked(_cpu_backend().correction_move(self.counts, self.values, larger.counts, larger.values))
        self.counts, self.values, self._heads = larger.counts, larger.values, None

    def factors(self) -> tuple[tuple[int, tuple[float, ...], tuple[float, ...]], ...]:
        """Each group that has learned, with its packed factor and its targets."""
        counts, values = self.counts, self.values
        if not counts[_HEADS]:
            return ()
        first = _LISTS + len(self.shape.selected)
        learned = [(group, slot) for group, slot in enumerate(counts[first:len(counts) - counts[_ROOM]]) if slot]
        if self._heads is None:
            self._heads = self._laid_out(*learned[0])
        start, size, factor, whole = self._heads
        heads = [(group, whole(values, start + size * slot)) for group, slot in learned]
        return tuple([(group, head[:factor], head[factor:]) for group, head in heads])

    def _laid_out(self, group: int, slot: int) -> tuple[int, int, int, Any]:
        """Where heads lie, one after another, each a factor, its targets and as many coefficients: in bytes, from before the first."""
        found = array("Q", bytes(32))
        _checked(_cpu_backend().correction_place(self.counts, group, found))
        upper, factor, _, block = found
        size = 8 * (factor + 2 * block)
        return 8 * upper - slot * size, size, factor, Struct(f"={factor + block}d").unpack_from

    def restore(self, group: int, upper: array[float], targets: array[float]) -> None:
        _checked(_cpu_backend().correction_restore(self.counts, self.values, group, upper, targets))

    def lent(self) -> tuple[object, ...]:
        """The arrays as the library's functions take them."""
        return (*_library_binding.lent(self.counts, c_uint64, "Q"), *_library_binding.lent(self.values, c_double, "d"))


class SuccessorAdapter:
    """Fit a regularized correction from executed transitions without changing EVLE.

    Capture real activity once and reuse the snapshot for all action queries
    and the eventual update. Composed predictors share a correction across
    action descriptors. Independent action heads create a factor only for
    each action actually observed. Each adapter can store one context.

    The correction is two arrays this object owns, and the library does all
    that is done with them. save() writes them and load() carries on.
    """

    def __init__(self, predictor: SuccessorPredictor, *, prior_precision: float = 1.0,
                 observation_variance: float = 0.01, hidden_indices: Iterable[SupportsIndex] | None = None,
                 action_descriptors: Iterable[Iterable[float]] | None = None) -> None:
        model = predictor.network
        if model.device != "cpu" or model.layers[0].batch != 1:
            raise ValueError("successor adaptation requires a batch-one CPU predictor")
        self._predictor = predictor
        self._precision, self._noise = float(prior_precision), float(observation_variance)
        if not all(isfinite(value) and value > 0.0 for value in (self._precision, self._noise)):
            raise ValueError("prior_precision and observation_variance must be finite and positive")
        width = model.layers[-1].inputs
        self._indices = tuple(range(width)) if hidden_indices is None else tuple(map(index, hidden_indices))
        if len(set(self._indices)) != len(self._indices) or any(not 0 <= item < width for item in self._indices):
            raise ValueError("hidden_indices must contain distinct valid hidden coordinates")
        catalog = predictor._coefficients
        if action_descriptors is not None:
            if catalog is None:
                raise ValueError("new action descriptors require a composed successor predictor")
            catalog = _action_coefficients(action_descriptors, len(catalog[0]) - 1)
            if not catalog:
                raise ValueError("action_descriptors must supply at least one action")
        self._catalog = catalog
        self._actions = predictor._actions if catalog is None else len(catalog)
        self._outputs = predictor._feature_width
        self._packed_catalog = array("d", (value for row in catalog or () for value in row))
        self._all_actions = array("Q", range(self._actions))
        self._widths = model.layers[-2].outputs, model.layers[-1].outputs
        self._source = _predictor_signature(predictor)
        geometry = self._source, self._indices, self._catalog, self._precision, self._noise
        self._identity = sha256(repr(geometry).encode()).hexdigest()
        self._row = Struct(f"={self._outputs}d")
        self._activity = tuple(Struct(f"={width}f") for width in self._widths)
        # The last snapshot's tuples and what they are for the library.
        self._read: tuple[Any, Any, array[float], array[float]] = None, None, _EMPTY, _EMPTY
        self._correction = self._unlearned()
        self._lock = RLock()

    def _unlearned(self, room: int = 1) -> _Correction:
        shape = _Shape(self._widths[0], array("Q", self._indices), len(self._catalog[0]) if self._catalog else 0,
                       self._actions, self._outputs)
        return _Correction(shape, room).begin(self._precision, self._noise, self._packed_catalog)

    @property
    def predictor(self) -> SuccessorPredictor:
        """The batch-one predictor that supplies the frozen representation."""
        return self._predictor

    @property
    def revision(self) -> int:
        """Changes whenever the adapter learns or replaces its adaptation state."""
        return self._correction.counts[_REVISION]

    def capture(self) -> SuccessorSnapshot:
        """Read the most recent real observation without advancing the network."""
        activity, readout = self._predictor._network._layers[-2:]
        hidden, rates = activity.rates, readout.rates
        if type(hidden) is not array or type(rates) is not array or not hidden.typecode == rates.typecode == "f":
            return self._capture(hidden, rates)
        hidden, rates = hidden[:], rates[:]
        # Derive the tuples and the library's arrays from the same copies.
        first, last = self._activity
        shown, read = first.unpack(hidden), last.unpack(rates)
        self._read = shown, read, hidden, rates
        return SuccessorSnapshot(shown, read, self._source)

    def _capture(self, hidden: Iterable[float], rates: Iterable[float]) -> SuccessorSnapshot:
        return SuccessorSnapshot(tuple(hidden), tuple(rates), self._source)

    def _live(self) -> tuple[array[float], array[float]]:
        """Copies of the last two layers' rates."""
        activity, readout = self._predictor._network._layers[-2:]
        hidden, rates = activity.rates, readout.rates
        if type(hidden) is array and type(rates) is array and hidden.typecode == rates.typecode == "f":
            return hidden[:], rates[:]
        return array("d", hidden), array("d", rates)

    def _packed(self, snapshot: SuccessorSnapshot) -> tuple[array[float], array[float]]:
        """The snapshot's activity as the library takes it, copied only where the last call read another one."""
        if snapshot.source != self._source:
            raise ValueError("snapshot does not belong to this predictor")
        hidden, rates, packed_hidden, packed_rates = self._read
        if hidden is snapshot.hidden and rates is snapshot.rates:
            return packed_hidden, packed_rates
        if (len(snapshot.hidden), len(snapshot.rates)) != self._widths:
            raise ValueError("snapshot does not belong to this predictor")
        packed = array("d", snapshot.hidden), array("d", snapshot.rates)
        if type(snapshot.hidden) is tuple and type(snapshot.rates) is tuple:
            self._read = snapshot.hidden, snapshot.rates, *packed
        return packed

    def _menu(self, actions: Iterable[SupportsIndex] | None) -> array[int]:
        """Action indices as the library takes them. It refuses those past the catalog."""
        if actions is None:
            return self._all_actions
        try:
            return array("Q", actions)
        except OverflowError as error:
            raise ValueError("action index is outside the adapter's catalog") from error

    def _forecast(self, activity: tuple[array[float], array[float]], actions: array[int], predict: bool,
                  uncertainty: bool) -> tuple[array[float], array[float]]:
        means = array("d", bytes(8 * len(actions) * self._outputs)) if predict else _EMPTY
        variances = array("d", bytes(8 * len(actions))) if uncertainty else _EMPTY
        with self._lock:
            self._correction.forecast(*activity, actions, means, variances)
        return means, variances

    def _forecast_menu(self, activity: tuple[array[float], array[float]], actions: array[int], predict: bool,
                       uncertainty: bool) -> tuple[array[float], array[float]]:
        """A forecast that compensates every sum where descriptors tell a menu's only action apart."""
        if len(actions) != 1 or self._catalog is None:
            return self._forecast(activity, actions, predict, uncertainty)
        means = array("d", bytes(8 * self._outputs)) if predict else _EMPTY
        variances = array("d", bytes(8)) if uncertainty else _EMPTY
        with self._lock:
            self._correction.forecast_one(*activity, actions[0], means, variances)
        return means, variances

    def predict(self, snapshot: SuccessorSnapshot, *, actions: Iterable[SupportsIndex] | None = None,
                uncertainty: bool = True) -> tuple[AdaptiveForecast, ...]:
        """Forecast with the current correction. Variance excludes observation noise."""
        activity = self._packed(snapshot)
        means, variances = self._forecast_menu(activity, self._menu(actions), True, uncertainty)
        return tuple(map(AdaptiveForecast, self._row.iter_unpack(means), variances if uncertainty else repeat(None)))

    def predict_packed(self, snapshot: SuccessorSnapshot | None = None, *,
                       actions: Iterable[SupportsIndex] | None = None,
                       uncertainty: bool = True) -> tuple[memoryview, memoryview | None]:
        """Return read-only FP64 features and optional variances, capturing current rates by default."""
        # Freeze the activity before consuming a potentially stateful action iterator.
        activity = self._live() if snapshot is None else self._packed(snapshot)
        means, variances = self._forecast(activity, self._menu(actions), True, uncertainty)
        return memoryview(means).toreadonly(), memoryview(variances).toreadonly() if uncertainty else None

    def predict_into(self, means: array[float] | None, variances: array[float] | None = None, *,
                     snapshot: SuccessorSnapshot | None = None,
                     actions: Iterable[SupportsIndex] | None = None) -> None:
        """Fill distinct FP64 arrays. Pass None to skip a statistic. Discard outputs on error."""
        if means is variances:
            raise ValueError("provide at least one output and keep the two outputs distinct")
        activity = self._live() if snapshot is None else self._packed(snapshot)
        selected = self._menu(actions)
        if means is not None:
            if type(means) is not array or means.typecode != "d":
                raise TypeError("means must be a double array")
            if len(means) != len(selected) * self._outputs:
                raise ValueError("means must hold one feature vector per action")
        if variances is not None:
            if type(variances) is not array or variances.typecode != "d":
                raise TypeError("variances must be a double array")
            if len(variances) != len(selected):
                raise ValueError("variances must hold one value per action")
        with self._lock:
            self._correction.forecast(*activity, selected, _EMPTY if means is None else means,
                                      _EMPTY if variances is None else variances)

    def uncertainty(self, snapshot: SuccessorSnapshot, *,
                    actions: Iterable[SupportsIndex] | None = None) -> tuple[float, ...]:
        """Read epistemic variances for an action menu without computing predicted features."""
        return tuple(self._forecast_menu(self._packed(snapshot), self._menu(actions), False, True)[1])

    def _feature_rows(self, snapshot: SuccessorSnapshot, actions: Sequence[int]) -> Iterator[tuple[float, ...]]:
        """Planning holds the adapter lock. Each iterator owns its completed menu."""
        return self._row.iter_unpack(self._forecast_menu(self._packed(snapshot), array("Q", actions), True, False)[0])

    def update(self, snapshot: SuccessorSnapshot, executed_action: SupportsIndex,
               next_features: Iterable[float]) -> None:
        """Learn from the executed action and its observed successor features."""
        activity = self._packed(snapshot)
        action = index(executed_action)
        if not 0 <= action < self._actions:
            raise ValueError("action index is outside the adapter's catalog")
        target = array("d", next_features)
        if len(target) != self._outputs or not all(map(isfinite, target)):
            raise ValueError("next_features must contain one finite value per predicted feature")
        with self._lock:
            self._correction.update(*activity, action, target)

    def state_dict(self) -> dict[str, Any]:
        """Copy only the context's learned factors and compatibility information."""
        with self._lock:
            return self._saved(self._correction)

    def _saved(self, correction: _Correction) -> dict[str, Any]:
        return {"version": 1, "identity": self._identity, "factors": correction.factors()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Atomically replace the correction with a compatible stored context."""
        self._replace(self._restored(state))

    def _replace(self, correction: _Correction) -> None:
        with self._lock:
            correction.counts[_REVISION] = self._correction.counts[_REVISION] + 1
            self._correction = correction

    def _restored(self, state: Mapping[str, Any]) -> _Correction:
        if state["version"] != 1 or state["identity"] != self._identity:
            raise ValueError("successor adaptation state is incompatible with this predictor or prior")
        groups = 1 if self._catalog is not None else self._actions
        factors = tuple(state["factors"])
        correction = self._unlearned(min(max(1, len(factors)), groups))
        for group, upper, targets in factors:
            group = index(group)
            if not 0 <= group < groups:
                raise ValueError("invalid successor adaptation group")
            correction.restore(group, array("d", upper), array("d", targets))
        return correction

    def save(self, path: str | os.PathLike[str]) -> None:
        """Replace the file at `path` in one step with a checkpoint of the correction, which any language can load."""
        with self._lock:
            _checked(_files()["save"](*self._correction.lent(), os.fsencode(path)))

    def load(self, path: str | os.PathLike[str]) -> None:
        """Carry on from the checkpoint at `path`, which must come from an equally fitted predictor and this prior.

        The file does not name its predictor, so only the shapes, the prior and the catalog are compared.
        """
        name, lengths = os.fsencode(path), array("Q", bytes(16))
        _checked(_files()["saved"](name, *_library_binding.lent(lengths, c_uint64, "Q")))
        correction = self._unlearned()
        fixed = 2 + len(self._packed_catalog)
        described, settings = correction.counts[:_ROOM], correction.values[:fixed]
        selected = slice(_LISTS, _LISTS + len(self._indices))
        chosen = correction.counts[selected]
        correction.counts, correction.values = array("Q", bytes(8 * lengths[0])), array("d", bytes(8 * lengths[1]))
        _checked(_files()["load"](*correction.lent(), name))
        if (correction.counts[:_ROOM], correction.counts[selected], correction.values[:fixed]) != (
                described, chosen, settings):
            raise ValueError("the checkpoint holds a correction of another shape, prior or catalog")
        self._replace(correction)


def _predictor_signature(predictor: SuccessorPredictor) -> str:
    # State is portable across equally fitted predictors, regardless of live membrane activity.
    digest = sha256(repr((predictor._timing, predictor._coefficients, predictor._actions)).encode())
    for layer in predictor.network.layers:
        digest.update(repr((layer.inputs, layer.outputs, layer.activation)).encode())
        for values in (layer.weights, layer.bias, layer.tau_m, layer.tau_r):
            digest.update(b"\0" if values is None else b"\1" + array("d", values).tobytes())
    return digest.hexdigest()

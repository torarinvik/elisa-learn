"""Online residual prediction over frozen EVLE activity and action features."""

from __future__ import annotations

from array import array
from hashlib import sha256
from math import isfinite, sqrt
from itertools import repeat
from operator import index, itemgetter
from struct import iter_unpack, unpack
from threading import RLock
from typing import NamedTuple

from .._layers import _cpu_backend
from ._successor import _action_coefficients

_ZERO = array("d", [0.0])
_EMPTY = array("d")


class SuccessorSnapshot(NamedTuple):
    """Activity and baseline readout captured at the time of a real decision."""

    hidden: tuple[float, ...]
    rates: tuple[float, ...]
    source: str


class AdaptiveForecast(NamedTuple):
    """Predicted successor features and optional epistemic variance per feature."""

    features: tuple[float, ...]
    variance: float | None


class _SquareRootRidge:
    """A packed information factor and transformed targets, updated by Givens rotations."""

    def __init__(self, size, outputs, precision):
        self.size, self.outputs = size, outputs
        self.offsets = tuple(row * size - row * (row - 1) // 2 for row in range(size))
        self.upper = array("d", [0.0]) * (size * (size + 1) // 2)
        self.targets = array("d", [0.0]) * (size * outputs)
        diagonal = sqrt(precision)
        for offset in self.offsets:
            self.upper[offset] = diagonal
        self.weights = None

    def update(self, features, target):
        # Rotate working copies so a failed update never changes the live factor.
        upper, targets = self.upper[:], self.targets[:]
        backend = _cpu_backend()
        try:
            backend.ridge_update(upper, targets, self.size, array("d", features), array("d", target))
        except backend.RidgeError as error:
            raise FloatingPointError("successor evidence exceeded the finite range") from error
        self.upper, self.targets, self.weights = upper, targets, None

    def coefficients(self):
        if self.weights is None:
            weights = array("d", [0.0]) * len(self.targets)
            _cpu_backend().ridge_coefficients(self.upper, self.targets, self.size, weights)
            self.weights = weights
        return self.weights

    def mean(self, design):
        backend = _cpu_backend()
        result = array("d", [0.0]) * self.outputs
        try:
            backend.ridge_predict(self.coefficients(), self.size, design, result)
        except backend.RidgeError as error:
            raise FloatingPointError("successor forecast exceeded the finite range") from error
        return tuple(result)

    def variance(self, design):
        backend = _cpu_backend()
        try:
            return backend.ridge_variance(self.upper, array("d", design))
        except backend.RidgeError as error:
            raise FloatingPointError("successor variance exceeded the finite range") from error

    def restore(self, upper, targets):
        upper, targets = array("d", upper), array("d", targets)
        if (len(upper) != len(self.upper) or len(targets) != len(self.targets)
                or not all(map(isfinite, upper)) or not all(map(isfinite, targets))
                or any(upper[offset] <= 0.0 for offset in self.offsets)):
            raise ValueError("invalid successor adaptation factor")
        self.upper, self.targets, self.weights = upper, targets, None


class _IndependentHeads:
    """One-based slots for learned heads. Elisa replaces targets with weights on first use."""

    def __init__(self, adapter):
        self.slots = array("Q", [0]) * adapter._actions
        self.upper = array("d")
        self.rows = array("d")
        self.solved = bytearray()
        self.work = _ZERO * (adapter._width * adapter._outputs)
        for action, model in adapter._models.items():
            self.replace(action, model)

    def replace(self, action, model):
        slot = self.slots[action]
        if not slot:
            self.upper.extend(model.upper)
            self.rows.extend(model.targets)
            self.solved.append(0)
            self.slots[action] = len(self.solved)
        else:
            start = (slot - 1) * len(model.upper)
            self.upper[start:start + len(model.upper)] = model.upper
            start = (slot - 1) * len(model.targets)
            self.rows[start:start + len(model.targets)] = model.targets
            self.solved[slot - 1] = 0


class SuccessorAdapter:
    """Fit a regularized correction from executed transitions without changing EVLE.

    Capture real activity once and reuse the snapshot for all action queries
    and the eventual update. Composed predictors share a correction across
    action descriptors. Independent action heads create a factor only for
    each action actually observed. Each adapter can store one context.
    """

    def __init__(self, predictor, *, prior_precision=1.0, observation_variance=0.01,
                 hidden_indices=None, action_descriptors=None):
        model = predictor.network
        if model.device != "cpu" or model.layers[0].batch != 1:
            raise ValueError("successor adaptation requires a batch-one CPU predictor")
        self._predictor = predictor
        self._precision, self._noise = float(prior_precision), float(observation_variance)
        if not all(isfinite(value) and value > 0.0 for value in (self._precision, self._noise)):
            raise ValueError("prior_precision and observation_variance must be finite and positive")
        self._scale = 1.0 / sqrt(self._noise)
        width = model.layers[-1].inputs
        self._indices = tuple(range(width)) if hidden_indices is None else tuple(map(index, hidden_indices))
        if len(set(self._indices)) != len(self._indices) or any(not 0 <= item < width for item in self._indices):
            raise ValueError("hidden_indices must contain distinct valid hidden coordinates")
        self._select_hidden = (itemgetter(*self._indices)
                               if self._indices and self._indices != tuple(range(width)) else None)
        catalog = predictor._coefficients
        if action_descriptors is not None:
            if catalog is None:
                raise ValueError("new action descriptors require a composed successor predictor")
            catalog = _action_coefficients(action_descriptors, len(catalog[0]) - 1)
            if not catalog:
                raise ValueError("action_descriptors must supply at least one action")
        self._catalog = catalog
        self._actions = predictor._actions if catalog is None else len(catalog)
        self._default_menu = range(self._actions)
        self._width = (len(self._indices) + 1) * (1 if catalog is None else len(catalog[0]))
        self._outputs = predictor._feature_width
        if catalog is not None:
            self._packed_catalog = array("d", (value for row in catalog for value in row))
        self._all_actions = array("Q", self._default_menu)
        self._design_buffer = _ZERO * self._width
        self._heads = None
        # The independent heads' arguments for the snapshot and menu last forecast.
        self._prepared = None
        self._readout = (None, None)
        self._shape = model.layers[-2].outputs, model.layers[-1].outputs
        self._source = _predictor_signature(predictor)
        geometry = self._source, self._indices, self._catalog, self._precision, self._noise
        self._identity = sha256(repr(geometry).encode()).hexdigest()
        self._models = {}
        self._lock = RLock()
        self._revision = 0

    @property
    def predictor(self):
        """The batch-one predictor that supplies the frozen representation."""
        return self._predictor

    @property
    def revision(self):
        """Changes whenever the adapter learns or replaces its adaptation state."""
        return self._revision

    def capture(self):
        """Read the most recent real observation without advancing the network."""
        hidden, readout = self.predictor.network.layers[-2:]
        rates = readout.rates
        if self._catalog is None and type(rates) is array and rates.typecode == "f":
            # Derive the tuple and the private native buffer from the same copy.
            packed = rates[:]
            snapshot = SuccessorSnapshot(tuple(hidden.rates), unpack(f"={len(packed)}f", packed), self._source)
            with self._lock:
                self._readout = snapshot.rates, packed
            return snapshot
        return self._capture(hidden.rates, rates)

    def _capture(self, hidden, rates):
        return SuccessorSnapshot(tuple(hidden), tuple(rates), self._source)

    def _check_snapshot(self, snapshot):
        hidden, rates = self._shape
        if snapshot.source != self._source or len(snapshot.hidden) != hidden or len(snapshot.rates) != rates:
            raise ValueError("snapshot does not belong to this predictor")

    def _point(self, hidden):
        """Pack the intercept and only the requested coordinates for the native kernel."""
        if not self._indices:
            return (1.0,)
        if self._select_hidden is None:
            return (1.0,) + tuple(hidden)
        selected = self._select_hidden(hidden)
        return (1.0, selected) if len(self._indices) == 1 else (1.0,) + selected

    def _design(self, hidden, action):
        if not self._indices:
            return (action, (1.0,)) if self._catalog is None else (0, self._catalog[action])
        features = self._point(hidden)
        if self._catalog is None:
            return action, features
        return 0, tuple(coefficient * value for coefficient in self._catalog[action] for value in features)

    def _menu(self, actions):
        selected = tuple(map(index, actions))
        if any(not 0 <= action < self._actions for action in selected):
            raise ValueError("action index is outside the adapter's catalog")
        return selected

    def predict(self, snapshot, *, actions=None, uncertainty=True):
        """Forecast with the current correction. Variance excludes observation noise."""
        self._check_snapshot(snapshot)
        selected = self._default_menu if actions is None else self._menu(actions)
        with self._lock:
            return self._predict(snapshot, selected, uncertainty)

    def _activity(self, snapshot, predict):
        if snapshot is not None:
            self._check_snapshot(snapshot)
            return tuple(snapshot.hidden), tuple(snapshot.rates) if predict else None
        # Freeze the inputs before consuming a potentially stateful action iterator.
        activity, readout = self.predictor.network.layers[-2:]
        hidden = tuple(activity.rates)
        rates = readout.rates[:] if predict else None
        if len(hidden) != activity.outputs or (predict and len(rates) != readout.outputs):
            raise ValueError("activity does not match the predictor")
        if predict and self._catalog is not None:
            rates = tuple(rates)
        return hidden, rates

    def predict_packed(self, snapshot=None, *, actions=None, uncertainty=True):
        """Return read-only FP64 features and optional variances, capturing current rates by default."""
        hidden, rates = self._activity(snapshot, True)
        selected = self._default_menu if actions is None else self._menu(actions)
        with self._lock:
            means, variances = self._forecast(hidden, selected, rates, uncertainty)
        return memoryview(means).toreadonly(), memoryview(variances).toreadonly() if uncertainty else None

    def predict_into(self, means, variances=None, *, snapshot=None, actions=None):
        """Fill distinct FP64 arrays. Pass None to skip a statistic. Discard outputs on error."""
        if means is variances:
            raise ValueError("provide at least one output and keep the two outputs distinct")
        hidden, rates = self._activity(snapshot, means is not None)
        selected = self._default_menu if actions is None else self._menu(actions)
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
        if selected:
            with self._lock:
                self._score_into(hidden, selected, rates, means if means is not None else _EMPTY,
                                 variances if variances is not None else _EMPTY)

    def uncertainty(self, snapshot, *, actions=None):
        """Read epistemic variances for an action menu without computing predicted features."""
        self._check_snapshot(snapshot)
        selected = self._default_menu if actions is None else self._menu(actions)
        with self._lock:
            if len(selected) > 1:
                return unpack(f"={len(selected)}d", self._forecast(snapshot.hidden, selected, None, True)[1])
            return tuple(self._variance(self._models.get(group), design)
                         for group, design in (self._design(snapshot.hidden, action) for action in selected))

    def _variance(self, model, design):
        variance = (sum(value * value / self._precision for value in design) if model is None
                    else model.variance(design))
        if not isfinite(variance):
            raise FloatingPointError("successor variance exceeded the finite range")
        return variance

    def _feature_rows(self, snapshot, actions):
        """Planning holds the adapter lock. Each iterator owns its completed menu."""
        if len(actions) > 1:
            return self._forecast_rows(snapshot, actions, False)[0]
        return (entry.features for entry in self._predict(snapshot, actions, False))

    def _forecast_rows(self, snapshot, actions, uncertainty):
        means, variances = self._forecast(snapshot.hidden, actions, snapshot.rates, uncertainty)
        return iter_unpack(f"={self._outputs}d", means), variances

    def _predict(self, snapshot, actions, uncertainty):
        if len(actions) > 1:
            rows, variances = self._forecast_rows(snapshot, actions, uncertainty)
            return tuple(map(AdaptiveForecast, rows, variances if uncertainty else repeat(None)))
        baseline = self.predictor._effects_from_rates(snapshot.rates, actions, self._catalog)
        forecasts = []
        for action, prediction in zip(actions, baseline):
            group, design = self._design(snapshot.hidden, action)
            forecasts.append(self._correction(prediction, design, self._models.get(group), uncertainty))
        return tuple(forecasts)

    def _forecast(self, hidden, actions, rates, uncertainty):
        means = _ZERO * (len(actions) * self._outputs) if rates is not None else _EMPTY
        variances = _ZERO * len(actions) if uncertainty else _EMPTY
        if actions:
            self._score_into(hidden, actions, rates, means, variances)
        return means, variances

    def _score_into(self, hidden, actions, rates, means, variances):
        backend = _cpu_backend()
        try:
            if self._catalog is None:
                prepared = self._prepared
                if (prepared is None or prepared[0] is not hidden or prepared[1] is not rates
                        or prepared[2] is not actions or prepared[3] is not self._heads):
                    prepared = self._prepare_independent(hidden, actions, rates)
                score = backend.ridge_independent_f32 if prepared[4] else backend.ridge_independent
                score(*prepared[5], means, variances)
            else:
                predict = rates is not None
                codes = self._all_actions if actions is self._default_menu else array("Q", actions)
                point = self._point(hidden)
                model = self._models.get(0)
                weights = model.coefficients() if predict and model is not None else ()
                backend.ridge_forecast(model.upper if model is not None else (), weights, self._precision,
                                       point, self._packed_catalog, codes, rates if predict else (),
                                       self._design_buffer, means, variances)
        except backend.RidgeError as error:
            raise FloatingPointError("successor forecast exceeded the finite range") from error

    def _prepare_independent(self, hidden, actions, rates):
        """Pack the independent heads' arguments once for a snapshot and menu; the lock is held."""
        if self._heads is None:
            self._heads = _IndependentHeads(self)
        heads = self._heads
        codes = self._all_actions if actions is self._default_menu else array("Q", actions)
        packed_rates = ()
        if rates is not None:
            original, packed = self._readout
            packed_rates = packed if rates is original else rates
        single = type(packed_rates) is array and packed_rates.typecode == "f"
        arguments = (heads.upper, heads.rows, heads.solved, heads.slots, self._precision,
                     array("d", self._point(hidden)), codes, packed_rates, self._design_buffer, heads.work)
        self._prepared = prepared = hidden, rates, actions, heads, single, arguments
        return prepared

    def _correction(self, prediction, design, model, uncertainty):
        if model is not None:
            prediction = tuple(value + shift for value, shift in zip(prediction, model.mean(design)))
        if not all(map(isfinite, prediction)):
            raise FloatingPointError("successor forecast requires finite activity and readout")
        variance = self._variance(model, design) if uncertainty else None
        return AdaptiveForecast(prediction, variance)

    def update(self, snapshot, executed_action, next_features):
        """Learn from the executed action and its observed successor features."""
        self._check_snapshot(snapshot)
        action, = self._menu((executed_action,))
        target = tuple(map(float, next_features))
        if len(target) != self._outputs or not all(map(isfinite, target)):
            raise ValueError("next_features must contain one finite value per predicted feature")
        baseline, = self.predictor._effects_from_rates(snapshot.rates, (action,), self._catalog)
        group, design = self._design(snapshot.hidden, action)
        weighted = [value * self._scale for value in design]
        residual = [(actual - expected) * self._scale for actual, expected in zip(target, baseline)]
        if not all(map(isfinite, weighted)) or not all(map(isfinite, residual)):
            raise FloatingPointError("successor evidence exceeded the finite range")
        with self._lock:
            model = self._models.get(group)
            if model is None:
                model = _SquareRootRidge(self._width, self._outputs, self._precision)
            model.update(weighted, residual)
            self._models[group] = model
            self._revision += 1
            if self._heads is not None:
                heads, self._heads = self._heads, None
                heads.replace(group, model)
                self._heads = heads

    def state_dict(self):
        """Copy only the context's learned factors and compatibility information."""
        with self._lock:
            return self._save_models(self._models)

    def _save_models(self, models):
        return {"version": 1, "identity": self._identity,
                "factors": tuple((group, tuple(model.upper), tuple(model.targets))
                                 for group, model in sorted(models.items()))}

    def load_state_dict(self, state):
        """Atomically replace the correction with a compatible stored context."""
        models = self._load_models(state)
        with self._lock:
            self._models = models
            self._heads = None
            self._revision += 1

    def _load_models(self, state):
        if state["version"] != 1 or state["identity"] != self._identity:
            raise ValueError("successor adaptation state is incompatible with this predictor or prior")
        models = {}
        groups = 1 if self._catalog is not None else self._actions
        for group, upper, targets in state["factors"]:
            group = index(group)
            if group in models or not 0 <= group < groups:
                raise ValueError("invalid successor adaptation group")
            model = _SquareRootRidge(self._width, self._outputs, self._precision)
            model.restore(upper, targets)
            models[group] = model
        return models


def _predictor_signature(predictor):
    # State is portable across equally fitted predictors, regardless of live membrane activity.
    digest = sha256(repr((predictor._timing, predictor._coefficients, predictor._actions)).encode())
    for layer in predictor.network.layers:
        digest.update(repr((layer.inputs, layer.outputs, layer.activation)).encode())
        for values in (layer.weights, layer.bias, layer.tau_m, layer.tau_r):
            digest.update(b"\0" if values is None else b"\1" + array("d", values).tobytes())
    return digest.hexdigest()

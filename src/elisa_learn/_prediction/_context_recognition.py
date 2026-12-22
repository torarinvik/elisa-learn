"""Recognize stored successor models from real action evidence."""

from __future__ import annotations

from array import array
from collections.abc import Hashable, Iterable, Mapping
from itertools import combinations
from math import dist, exp, expm1, fsum, hypot, isfinite, log, log1p, sqrt
from operator import index
from threading import RLock
from typing import NamedTuple, SupportsIndex

from ._successor_adaptation import SuccessorAdapter, SuccessorSnapshot

_PROBE_CACHE_VALUES = 8192


class ContextBelief(NamedTuple):
    """Posterior over stored contexts and the additional unknown context."""

    probabilities: tuple[tuple[Hashable, float], ...]
    unknown_probability: float

    def resolve(self, minimum_probability: float = 0.9) -> Hashable | None:
        """Return a sufficiently probable known context, or None."""
        if not 0.0 < minimum_probability <= 1.0:
            raise ValueError("minimum_probability must be in (0, 1]")
        context, probability = max(self.probabilities, key=lambda item: item[1])
        if probability >= minimum_probability and probability > self.unknown_probability:
            return context
        return None


class _Prediction(NamedTuple):
    features: tuple[float, ...]
    deviation: float


class SuccessorContextFilter:
    """Infer which stored correction is active from action-conditioned outcomes.

    All hypotheses share the same observed EVLE activity. A switch probability
    mixes the original prior back in once per real transition. An optional
    broad predictive distribution reserves probability for an unknown context.
    The filter reads stored factors without learning into them.
    """

    def __init__(
        self, adapter: SuccessorAdapter, contexts: Mapping[Hashable, Mapping[str, object]], *,
        switch_probability: float = 0.0, unknown_prior: float = 0.05, unknown_variance: float = 4.0,
        observation_variance: float | None = None,
    ) -> None:
        if not contexts or None in contexts:
            raise ValueError("supply at least one known context, with non-None identifiers")
        switch, unknown = float(switch_probability), float(unknown_prior)
        if not 0.0 <= switch <= 1.0 or not 0.0 <= unknown < 1.0:
            raise ValueError("switch_probability must be in [0, 1] and unknown_prior in [0, 1)")
        noise = adapter._noise if observation_variance is None else float(observation_variance)
        broad = float(unknown_variance)
        if not all(isfinite(value) and value > 0.0 for value in (noise, broad, noise + broad)):
            raise ValueError("observation and unknown variances must be finite and positive")
        self._adapter = adapter
        self._contexts = {key: adapter._restored(state) for key, state in contexts.items()}
        self._switch, self._unknown = switch, unknown
        self._noise, self._broad = noise, sqrt(noise + broad)
        self._probe_cache = {}
        hypotheses = len(contexts) + int(bool(unknown))
        self._pairs = hypotheses * (hypotheses - 1) // 2
        self._lock = RLock()
        self.reset()

    @property
    def adapter(self) -> SuccessorAdapter:
        """The shared adapter, which can receive a recognized correction."""
        return self._adapter

    @property
    def belief(self) -> ContextBelief:
        with self._lock:
            return ContextBelief(tuple(zip(self._contexts, self._probabilities)), self._probabilities[-1])

    def reset(self, *, prior: Mapping[Hashable, float] | None = None) -> ContextBelief:
        """Restore a prior, optionally weighting a subset of the known contexts."""
        if prior is not None and any(key not in self._contexts for key in prior):
            raise ValueError("prior contains an unregistered context")
        weights = (1.0,) * len(self._contexts) if prior is None else tuple(
            float(prior.get(key, 0.0)) for key in self._contexts)
        if not all(isfinite(weight) and weight >= 0.0 for weight in weights) or not any(weights):
            raise ValueError("prior context weights must be finite, nonnegative, and nonzero in total")
        largest = max(weights)
        scaled = tuple(weight / largest for weight in weights)
        total = fsum(scaled)
        with self._lock:
            self._prior = (*(weight / total * (1.0 - self._unknown) for weight in scaled), self._unknown)
            self._probabilities = self._prior
            return self.belief

    def _menu(self, actions):
        selected = tuple(map(index, actions))
        if any(not 0 <= action < self.adapter._actions for action in selected):
            raise ValueError("action index is outside the adapter's catalog")
        return selected

    def _before_evidence(self):
        return tuple((1.0 - self._switch) * posterior + self._switch * prior
                     for posterior, prior in zip(self._probabilities, self._prior))

    def _predictions(self, snapshot, actions, prior, *, residual_only=False):
        adapter = self.adapter
        hidden, rates = (array("d", values) for values in adapter._packed(snapshot))
        if residual_only:
            rates = array("d", bytes(8 * len(rates)))
        baseline = ((rates[:adapter._outputs],) * len(actions) if residual_only
                    else adapter.predictor._effects_from_rates(rates, actions, adapter._packed_catalog))
        for action, features in zip(actions, baseline):
            if not all(map(isfinite, features)):
                raise FloatingPointError("successor forecast requires finite readout")
            variance = array("d", (0.0,))
            candidates = []
            for weight, correction in zip(prior, self._contexts.values()):
                if weight:
                    means = array("d", bytes(8 * adapter._outputs))
                    correction.forecast_one(hidden, rates, action, means, variance)
                    deviation = hypot(sqrt(variance[0]), sqrt(self._noise))
                    candidates.append((weight, _Prediction(tuple(means), deviation)))
                else:
                    candidates.append((0.0, None))
            unknown = _Prediction(tuple(features), self._broad) if prior[-1] else None
            candidates.append((prior[-1], unknown))
            yield candidates

    def observe(
        self, snapshot: SuccessorSnapshot, executed_action: SupportsIndex, next_features: Iterable[float],
    ) -> ContextBelief:
        """Condition on the successor of one confirmed real action."""
        adapter = self.adapter
        adapter._packed(snapshot)
        actions = self._menu((executed_action,))
        actual = tuple(map(float, next_features))
        if len(actual) != adapter._outputs or not all(map(isfinite, actual)):
            raise ValueError("next_features must contain one finite value per predicted feature")
        with self._lock:
            predictions, = self._predictions(snapshot, actions, self._before_evidence())
            log_weights = tuple(_log_weight(weight, predicted, actual) if weight else float("-inf")
                                for weight, predicted in predictions)
            largest = max(log_weights)
            if not isfinite(largest):
                raise FloatingPointError("successor evidence is outside the finite likelihood range")
            masses = tuple(exp(weight - largest) for weight in log_weights)
            total = fsum(masses)
            self._probabilities = tuple(mass / total for mass in masses)
            return self.belief

    def probe_scores(self, snapshot: SuccessorSnapshot, *, actions: Iterable[SupportsIndex]) -> tuple[float, ...]:
        """Order legal probes by posterior-weighted separation of predicted outcomes."""
        self.adapter._packed(snapshot)
        selected = self._menu(actions)
        with self._lock:
            prior = self._before_evidence()
            if self.adapter._indices or self._pairs > _PROBE_CACHE_VALUES:
                return tuple(_separation(predictions) for predictions in
                             self._predictions(snapshot, selected, prior, residual_only=True))
            return self._cached_scores(snapshot, selected, prior)

    def _cached_scores(self, snapshot, actions, prior):
        # Action-only corrections share a baseline translation. Pair distances
        # depend solely on the action and the stored factors, not on the live frame.
        active = prior if self._unknown else prior[:-1]
        weighted = tuple((position, 2.0 * left * right)
                         for position, (left, right) in enumerate(combinations(active, 2)) if left and right)
        if not weighted:
            return (0.0,) * len(actions)
        full = (1.0,) * len(self._contexts) + (float(bool(self._unknown)),)
        scores = []
        for action in actions:
            distances = self._probe_cache.get(action)
            if distances is None:
                candidates, = self._predictions(snapshot, (action,), full, residual_only=True)
                forecasts = tuple(prediction for weight, prediction in candidates if weight)
                distances = array("d", (_distribution_distance(left, right)
                                        for left, right in combinations(forecasts, 2)))
                if (len(self._probe_cache) + 1) * self._pairs <= _PROBE_CACHE_VALUES:
                    self._probe_cache[action] = distances
            scores.append(fsum(mass * distances[position] for position, mass in weighted))
        return tuple(scores)

    def activate(self, context: Hashable) -> None:
        """Install a copy of the stored correction in the adapter used for acting."""
        with self._lock:
            state = self.adapter._saved(self._contexts[context])
            self.adapter.load_state_dict(state)


def _log_weight(weight, prediction, actual):
    scaled_distance = dist(actual, prediction.features) / prediction.deviation
    return log(weight) - len(actual) * log(prediction.deviation) - 0.5 * scaled_distance * scaled_distance


def _separation(predictions):
    # Equal forecasts contribute zero separation from one another.
    groups = {}
    for weight, prediction in predictions:
        if weight:
            groups[prediction] = groups.get(prediction, 0.0) + weight
    return fsum(2.0 * first_mass * second_mass * _distribution_distance(first, second)
                for (first, first_mass), (second, second_mass) in combinations(groups.items(), 2))


def _distribution_distance(first, second):
    # Squared Hellinger distance for isotropic Gaussian predictive distributions.
    low, high = sorted((first.deviation, second.deviation))
    spread = low / high
    if spread == 0.0:
        return 1.0
    log_shape = -log1p((1.0 - spread) * (1.0 - spread) / (2.0 * spread))
    difference = dist(first.features, second.features) / hypot(low, high)
    return -expm1(0.5 * len(first.features) * log_shape - 0.25 * difference * difference)

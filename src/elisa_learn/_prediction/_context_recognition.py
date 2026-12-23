"""Recognize stored successor models from real action evidence."""

from __future__ import annotations

from array import array
from collections.abc import Hashable, Iterable, Mapping
from math import isfinite
from operator import index
from threading import RLock
from typing import NamedTuple, SupportsIndex

from .._layers import _cpu_backend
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
        count, features, self._native = len(contexts), adapter._outputs, _cpu_backend()
        # The belief as the native library keeps it, and what it last answered: each context's chance, the unknown one's last.
        self._belief = array("d", bytes(8 * self._native.context_length(count)))
        self._chances = array("d", bytes(8 * (count + 1)))
        # The contexts' forecasts for one action, a row each, and where each correction writes its own.
        self._means, self._variances = array("d", bytes(8 * count * features)), array("d", bytes(8 * count))
        means, variances = memoryview(self._means), memoryview(self._variances)
        self._forecasts = tuple((correction, means[row * features:(row + 1) * features], variances[row:row + 1])
                                for row, correction in enumerate(self._contexts.values()))
        self._still = array("d", bytes(8 * features))
        self._score, self._probe_cache = array("d", (0.0,)), {}
        hypotheses = count + int(bool(unknown))
        self._pairs = hypotheses * (hypotheses - 1) // 2
        self._lock = RLock()
        self._checked(self._native.context_begin(self._belief, switch, unknown, noise, broad, array("d", (1.0,)) * count))
        self._read()

    @property
    def adapter(self) -> SuccessorAdapter:
        """The shared adapter, which can receive a recognized correction."""
        return self._adapter

    @property
    def belief(self) -> ContextBelief:
        with self._lock:
            return self._known

    def _read(self) -> ContextBelief:
        """Read what is believed after a change."""
        self._checked(self._native.context_read(self._belief, self._chances))
        chances = self._chances.tolist()
        self._known = ContextBelief(tuple(zip(self._contexts, chances)), chances[-1])
        return self._known

    def reset(self, *, prior: Mapping[Hashable, float] | None = None) -> ContextBelief:
        """Restore a prior, optionally weighting a subset of the known contexts."""
        if prior is not None and any(key not in self._contexts for key in prior):
            raise ValueError("prior contains an unregistered context")
        weights = array("d", (1.0,)) * len(self._contexts) if prior is None else array(
            "d", (float(prior.get(key, 0.0)) for key in self._contexts))
        with self._lock:
            if self._native.context_restart(self._belief, weights):
                raise ValueError("prior context weights must be finite, nonnegative, and nonzero in total")
            return self._read()

    def _menu(self, actions: Iterable[SupportsIndex]) -> tuple[int, ...]:
        selected = tuple(map(index, actions))
        if any(not 0 <= action < self.adapter._actions for action in selected):
            raise ValueError("action index is outside the adapter's catalog")
        return selected

    @staticmethod
    def _checked(status: int) -> None:
        if status:
            raise RuntimeError(f"the CPU backend refused the context belief (status {status})")

    def _expect(self) -> None:
        """Work out each context's chance before the next outcome."""
        self._checked(self._native.context_expect(self._belief, self._chances))

    def _forecast(self, hidden: array[float], rates: array[float], action: int, *, every: bool = False) -> None:
        """Write what the contexts forecast for an action, those without any chance only if every one is wanted."""
        for chance, (correction, means, variance) in zip(self._chances, self._forecasts):
            if chance or every:
                correction.forecast_one(hidden, rates, action, means, variance)

    def _activity(self, snapshot: SuccessorSnapshot, *,
                  residual_only: bool = False) -> tuple[array[float], array[float]]:
        """The frame's activity as doubles, without the predictor's own forecast if only the corrections count."""
        hidden, rates = (array("d", values) for values in self.adapter._packed(snapshot))
        return hidden, array("d", bytes(8 * len(rates))) if residual_only else rates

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
            self._expect()
            hidden, rates = self._activity(snapshot)
            baseline, = adapter.predictor._effects_from_rates(rates, actions, adapter._packed_catalog)
            if not all(map(isfinite, baseline)):
                raise FloatingPointError("successor forecast requires finite readout")
            self._forecast(hidden, rates, actions[0])
            if self._native.context_observe(self._belief, self._means, self._variances, array("d", baseline),
                                            array("d", actual)):
                raise FloatingPointError("successor evidence is outside the finite likelihood range")
            return self._read()

    def probe_scores(self, snapshot: SuccessorSnapshot, *, actions: Iterable[SupportsIndex]) -> tuple[float, ...]:
        """Order legal probes by posterior-weighted separation of predicted outcomes."""
        self.adapter._packed(snapshot)
        selected = self._menu(actions)
        with self._lock:
            self._expect()
            # A shared translation separates no two contexts, so the predictor's own forecast is left out.
            if self.adapter._indices or self._pairs > _PROBE_CACHE_VALUES:
                activity = self._activity(snapshot, residual_only=True)
                return tuple([self._spread(activity, action) for action in selected])
            return tuple([self._weighed(snapshot, action) for action in selected])

    def _spread(self, activity: tuple[array[float], array[float]], action: int) -> float:
        self._forecast(*activity, action)
        self._checked(self._native.context_spread(self._belief, self._means, self._variances, self._still, self._score))
        return self._score[0]

    def _weighed(self, snapshot: SuccessorSnapshot, action: int) -> float:
        # Pair distances depend solely on the action and the stored factors, not on the live frame.
        distances = self._probe_cache.get(action)
        if distances is None:
            distances = array("d", bytes(8 * self._pairs))
            self._forecast(*self._activity(snapshot, residual_only=True), action, every=True)
            self._checked(self._native.context_distances(self._belief, self._means, self._variances, self._still,
                                                         distances))
            if (len(self._probe_cache) + 1) * self._pairs <= _PROBE_CACHE_VALUES:
                self._probe_cache[action] = distances
        self._checked(self._native.context_weigh(self._belief, distances, self._score))
        return self._score[0]

    def activate(self, context: Hashable) -> None:
        """Install a copy of the stored correction in the adapter used for acting."""
        with self._lock:
            state = self.adapter._saved(self._contexts[context])
            self.adapter.load_state_dict(state)

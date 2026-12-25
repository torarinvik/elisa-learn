"""Recognize stored successor models from real action evidence."""

from __future__ import annotations

from array import array
from collections.abc import Hashable, Iterable, Mapping
from ctypes import Structure, addressof, byref, c_char, c_double, c_uint64, c_void_p
from math import isfinite
from threading import RLock
from typing import TYPE_CHECKING, Any, NamedTuple, SupportsIndex

from .._callers import Closed, Uncopied
from .._handles import Handle
from .._library_binding import explained
from .._library_calls import lend, lend_indices, lend_rows, quick, sizing, whole
from ._successor_adaptation import SuccessorAdapter, SuccessorSnapshot

if TYPE_CHECKING:
    from .._types import FilePath

# How many numbers a filter keeps at most, so that a probe asked for again needs no forecast.
_PROBE_CACHE_VALUES = 8192
# The status that says that something is infinite or not a number.
_NONFINITE = 2
# The status that says that there is no such action.
_NO_ACTION = 11


class _Lent(Structure):
    """`ElisaLearnCorrection`."""

    _fields_ = [("counts", c_void_p), ("count_length", c_uint64), ("values", c_void_p), ("value_length", c_uint64)]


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


class SuccessorContextFilter(Uncopied, Closed):
    """Infer which stored correction is active from action-conditioned outcomes.

    All hypotheses share the same observed EVLE activity. A switch probability
    mixes the original prior back in once per real transition. An optional
    broad predictive distribution reserves probability for an unknown context.
    The filter reads stored factors without learning into them.
    """

    _own_copy = "another made from the same contexts"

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
        count = len(contexts)
        # The belief as the library keeps it, and what it last answered: each context's chance, the unknown one's last.
        self._hold(Handle("owned_context", *map(c_double, (switch, unknown, noise, broad)), *lend(array("d", (1.0,)) * count)))
        self._chances = array("d", bytes(8 * (count + 1)))
        self._lent = (_Lent * count)(*[_Lent(*_place(one.counts), *_place(one.values)) for one in self._contexts.values()])
        self._lock = RLock()
        size = adapter._actions * sizing("context_pairs")(*lend(self._belief))
        self._kept = array("d", (float("nan"),)) * (0 if adapter._indices or size > _PROBE_CACHE_VALUES else size)
        self._read()

    def _hold(self, belief: Handle) -> None:
        self._handle = belief
        self._belief, = belief.lent("d")

    def save(self, path: FilePath) -> None:
        """Keep the belief and its settings in a file, for restore(). Keep the contexts too."""
        with self._lock:
            self._handle.save(path)

    def restore(self, path: FilePath) -> ContextBelief:
        """Go on from the belief that a file holds, with its settings. It is about as many contexts, in the order of these."""
        belief = Handle.load("owned_context", path)
        with self._lock:
            if belief.places(1)[1] != len(self._belief):
                raise ValueError("the file has a belief about another number of contexts")
            self._hold(belief)
            # What probes were found to tell may have come from other settings.
            self._kept[:] = array("d", (float("nan"),)) * len(self._kept)
            return self._read()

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
        self._checked(quick("context_read")(*lend(self._belief), *lend(self._chances)))
        return self._believed(self._chances.tolist())

    def _believed(self, chances: list[float]) -> ContextBelief:
        self._known = ContextBelief(tuple(zip(self._contexts, chances)), chances[-1])
        return self._known

    def reset(self, *, prior: Mapping[Hashable, float] | None = None) -> ContextBelief:
        """Restore a prior, optionally weighting a subset of the known contexts."""
        if prior is not None and any(key not in self._contexts for key in prior):
            raise ValueError("prior contains an unregistered context")
        weights = array("d", (1.0,)) * len(self._contexts) if prior is None else array(
            "d", (float(prior.get(key, 0.0)) for key in self._contexts))
        with self._lock:
            if quick("context_restart")(*lend(self._belief), *lend(weights)):
                raise ValueError("prior context weights must be finite, nonnegative, and nonzero in total")
            return self._read()

    @staticmethod
    def _checked(status: int) -> None:
        if status == _NO_ACTION:
            raise ValueError("action index is outside the adapter's catalog")
        if status:
            raise RuntimeError(f"the library refused the context belief: {explained(status)}")

    def observe(
        self, snapshot: SuccessorSnapshot, executed_action: SupportsIndex, next_features: Iterable[float],
    ) -> ContextBelief:
        """Condition on the successor of one confirmed real action."""
        adapter = self.adapter
        activity = adapter._packed(snapshot)
        actual = tuple(map(float, next_features))
        if len(actual) != adapter._outputs or not all(map(isfinite, actual)):
            raise ValueError("next_features must contain one finite value per predicted feature")
        with self._lock:
            return self._believed(self._followed(*activity, (executed_action,), actual, 1).tolist())

    def follow(self, hidden: Iterable[float], rates: Iterable[float], executed_actions: Iterable[SupportsIndex],
               next_features: Iterable[float]) -> memoryview[float]:
        """Condition on a recorded stretch of real steps in one call, and return the chances after each.

        hidden and rates are flat rows of the predictor's last two layers' rates before each step, as a snapshot has them,
        and next_features flat rows of what each action led to. Buffers of single or double precision, and of 64-bit
        integers for the actions, are read where they are, which spares converting them. The result has shape (steps, contexts + 1), the unknown
        context's chance last. After an error the steps before the one that caused it are taken in.
        """
        steps = executed_actions if hasattr(executed_actions, "__len__") else tuple(executed_actions)
        with self._lock:
            try:
                chances = self._followed(hidden, rates, steps, next_features, len(steps))
            finally:
                self._read()
        return memoryview(chances).cast("B").cast("d", (len(steps), len(self._chances)))

    def _followed(self, hidden: Iterable[float], rates: Iterable[float], actions: Iterable[SupportsIndex],
                  features: Iterable[float], steps: int) -> array[float]:
        chances = array("d", bytes(8 * steps * len(self._chances)))
        status = quick("context_follow")(*lend(self._belief), byref(self._lent), whole(len(self._lent)), *lend_rows(hidden),
                                         *lend_rows(rates), *lend_indices(actions), *lend_rows(features), *lend(chances))
        if status == _NONFINITE:
            raise FloatingPointError("successor evidence is outside the finite likelihood range")
        if status == _NO_ACTION:
            raise ValueError("action index is outside the adapter's catalog")
        if status:
            raise ValueError(f"the stretch does not fit the predictor: {explained(status)}")
        return chances

    def probe_scores(self, snapshot: SuccessorSnapshot, *, actions: Iterable[SupportsIndex]) -> tuple[float, ...]:
        """Order legal probes by posterior-weighted separation of predicted outcomes."""
        hidden, selected = self.adapter._packed(snapshot)[0], tuple(actions)
        scores = array("d", bytes(8 * len(selected)))
        with self._lock:
            status = quick("context_probe")(*lend(self._belief), byref(self._lent), whole(len(self._lent)), *lend_rows(hidden),
                                            *lend_indices(selected), *lend(self._kept), *lend(scores))
        if status == _NONFINITE:
            raise FloatingPointError("successor forecast requires finite activity")
        self._checked(status)
        return tuple(scores)

    def activate(self, context: Hashable) -> None:
        """Install a copy of the stored correction in the adapter used for acting."""
        with self._lock:
            self.adapter._replace(self._contexts[context])


def _place(buffer: memoryview[Any]) -> tuple[int, int]:
    """Where a buffer that stays as long as it is lies, and how long it is."""
    return addressof(c_char.from_buffer(buffer)), len(buffer)

"""Bounded search through a successor predictor's imagined observations."""

from __future__ import annotations

from array import array
from contextlib import nullcontext
from itertools import islice
from operator import index
from threading import Lock
from typing import TYPE_CHECKING, Literal, SupportsIndex, Union

from .._prediction._successor import _action_coefficients
from ..networks._native_fit import dense_network_of
from ._contingent import (ContingentDecision, ContingentPlan, ContingentSuccessorPlanner, ObservationBranch,
                          ObservationOutcome)
from ._paths import Judge, PlannedSuccessor, best_path

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable

    from .._prediction._successor import SuccessorPredictor
    from .._prediction._successor_adaptation import SuccessorAdapter
    from .._types import Widths

    # The actions to choose from, or how to tell them from what is seen and the path so far.
    Choose = Callable[[tuple[float, ...], tuple[int, ...]], Iterable[SupportsIndex]]
    Menu = Union[Iterable[SupportsIndex], Choose]
    Score = Callable[[tuple[float, ...], tuple[int, ...]], float]
    Terminal = Callable[[tuple[float, ...], tuple[int, ...]], object]

_EMPTY = array("Q"), array("d")
# More steps or candidates than any search takes.
_MOST = 2 ** 62


class SuccessorPlanner:
    """Search a CPU successor predictor from its current batch-one state.

    The predictor must already have seen the current observation. A plan reads
    its parameters and membrane state, and never changes either.
    Each depth advances the surviving, nonterminal branches in one batch.
    """

    def __init__(self, predictor: SuccessorPredictor, *, beam_width: SupportsIndex = 4,
                 to_observation: Callable[[tuple[float, ...]], Iterable[float]] | None = None,
                 state_key: Callable[[tuple[float, ...]], Hashable] | None = None,
                 action_descriptors: Iterable[Iterable[float]] | None = None,
                 adapter: SuccessorAdapter | None = None) -> None:
        width = index(beam_width)
        if width < 1:
            raise ValueError("beam_width must be positive")
        model = predictor.network
        first = model._layers[0]
        if model.device != "cpu" or first.batch != 1:
            raise ValueError("planning requires a batch-one CPU successor predictor")
        if to_observation is None:
            if first.inputs != predictor._feature_width:
                raise ValueError("to_observation is required when prediction and input widths differ")
        elif not callable(to_observation):
            raise TypeError("to_observation must be callable")
        if state_key is not None and not callable(state_key):
            raise TypeError("state_key must be callable")
        coefficients = None
        if action_descriptors is not None:
            if predictor._coefficients is None:
                raise ValueError("new action descriptors require a predictor trained with action_descriptors")
            coefficients = _action_coefficients(action_descriptors, len(predictor._coefficients[0]) - 1)
            if not coefficients:
                raise ValueError("action_descriptors must supply at least one action")
        if adapter is not None and (adapter.predictor is not predictor or action_descriptors is not None):
            raise ValueError("the adapter must use this predictor and supply its action catalog")
        self._adapter = adapter
        self._catalog = None if coefficients is None else array("d", (value for row in coefficients for value in row))
        self._actions = predictor._actions if coefficients is None else len(coefficients)
        if adapter is not None:
            self._actions = adapter._actions
        self._state_key = state_key
        self._predictor = predictor
        self._width = width
        self._observation = to_observation
        self._shapes = self._layer_shapes()
        self._lock = Lock()

    def plan(self, observation: Iterable[float], actions: Menu, score: Score, *, horizon: SupportsIndex,
             terminal: Terminal | None = None, max_evaluations: SupportsIndex | None = None,
             search: Literal["beam", "graph"] = "beam") -> PlannedSuccessor | None:
        """Search after the live predictor has consumed observation.

        actions is a collection of action indices or a function of predicted
        observation and path. score and terminal receive the candidate successor
        features and full action path. The caller defines utility, including any
        accumulated rewards or path costs. A terminal candidate wins over a
        nonterminal one. Returns None if no admissible initial action remains.
        """
        steps = index(horizon)
        budget = self._actions * self._width * steps if max_evaluations is None else index(max_evaluations)
        if min(steps, budget) < 1:
            raise ValueError("horizon and max_evaluations must be positive")
        if search not in ("beam", "graph"):
            raise ValueError("search must be 'beam' or 'graph'")
        if search == "graph" and self._state_key is None:
            raise ValueError("graph search requires state_key")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("this planner already has an active search")
        try:
            with self._adapter._lock if self._adapter is not None else nullcontext():
                return self._search(tuple(observation), actions if callable(actions) else self._menu(actions), score,
                                    terminal, min(steps, _MOST), min(budget, _MOST), search == "graph")
        finally:
            self._lock.release()

    def _search(self, observed: tuple[float, ...], available: tuple[int, ...] | Choose, score: Score,
                terminal: Terminal | None, steps: int, budget: int, queueing: bool) -> PlannedSuccessor | None:
        model, adapter = self._predictor.network, self._adapter
        if self._layer_shapes() != self._shapes:
            raise RuntimeError("predictor layer shapes changed; make a new planner")
        if any(layer.backward_weights is not None for layer in model._layers):
            raise ValueError("planning expects a forward-only successor predictor")
        features = self._predictor._feature_width
        judge = Judge(observed, features, self._shapes[0][0],
                      menu=(lambda seen, path: self._menu(available(seen, path))) if callable(available)
                      else (lambda seen, path: available),
                      score=score, terminal=terminal, state_key=self._state_key, look=self._observation)
        catalog = self._predictor._wide_catalog if self._catalog is None else self._catalog
        # The search works on a copy, so it reads the live row and never moves it.
        return best_path(dense_network_of(model, moments=False), self._predictor._timing, judge, array("d", [0.0]),
                         features=features, actions=self._actions, catalog=catalog or _EMPTY[1],
                         correction=_EMPTY if adapter is None else (adapter._correction.counts, adapter._correction.values),
                         width=self._width, horizon=steps, budget=budget, queueing=queueing,
                         meeting=self._state_key is not None)

    def _layer_shapes(self) -> tuple[Widths, ...]:
        return tuple((layer.inputs, layer.outputs) for layer in self._predictor.network._layers)

    def _menu(self, actions: Iterable[SupportsIndex]) -> tuple[int, ...]:
        count = self._actions
        options = tuple(map(index, islice(actions, count + 1)))
        if len(set(options)) != len(options) or any(not 0 <= action < count for action in options):
            raise ValueError("each action menu must contain distinct valid action indices")
        return options

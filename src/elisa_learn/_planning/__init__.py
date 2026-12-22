"""Bounded search through a successor predictor's imagined observations."""

from array import array
from contextlib import nullcontext
from itertools import islice
from math import isfinite
from operator import index
from threading import Lock
from typing import NamedTuple

from .._prediction._successor import _action_coefficients
from ._contingent import (ContingentDecision, ContingentPlan, ContingentSuccessorPlanner, ObservationBranch,
                          ObservationOutcome)
from ._rollout import _RolloutBatch
from ._search import _BranchSearch


class PlannedSuccessor(NamedTuple):
    """The selected path, its final prediction, and the search work used to find it."""

    actions: tuple
    features: tuple
    predictions: tuple
    score: float
    terminal: bool
    evaluations: int
    imagined_steps: int


class _Trail(NamedTuple):
    path: tuple
    predictions: tuple
    observation: tuple
    state: bytes
    effects: tuple
    number: int


class _Branch(NamedTuple):
    path: tuple
    predictions: tuple
    features: tuple
    value: float
    terminal: bool
    parent_state: bytes


class SuccessorPlanner:
    """Search a CPU successor predictor from its current batch-one state.

    The predictor must already have seen the current observation. A plan reads
    its parameters and membrane state, and never changes either.
    Each depth advances the surviving, nonterminal branches in one batch.
    """

    def __init__(self, predictor, *, beam_width=4, to_observation=None, state_key=None, action_descriptors=None,
                 adapter=None):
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
        self._rollout = _RolloutBatch(model, predictor._timing, capture_hidden=adapter is not None)
        self._lock = Lock()

    def plan(self, observation, actions, score, *, horizon, terminal=None, max_evaluations=None, search="beam"):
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
                available = actions if callable(actions) else self._menu(actions)
                start, effects = self._rollout.start()
                observed = tuple(observation)
                # States are numbered in the order they are first reached.
                states = None if self._state_key is None else {self._state_key(observed): 0}
                root = _Trail((), (), observed, start, effects, 0)
                choice = _BranchSearch(queueing=search == "graph", width=self._width, horizon=steps, budget=budget)
                return self._search(root, available, score, terminal, states, choice, budget)
        finally:
            self._lock.release()

    def _search(self, root, available, score, terminal, states, choice, budget):
        frontier = [root]
        # Candidates that may still be continued, by number.
        waiting, best = {}, None
        while frontier:
            parents, branches, reached = [], [], []
            for parent, branch in self._expand(frontier, available, score, terminal, budget - choice.evaluated):
                parents.append(parent.number)
                branches.append(branch)
                if states is not None:
                    reached.append(states.setdefault(self._state_key(branch.features), len(states)))
            first = choice.evaluated + 1
            waiting.update(enumerate(branches, first))
            chosen = choice.offer(parents, [branch.value for branch in branches],
                                  [branch.terminal for branch in branches], reached)
            if choice.best >= first:
                best = branches[choice.best - first]
            frontier = self._continue([(number, waiting.pop(number)) for number in chosen])
            if not choice.queueing:
                waiting.clear()
        if best is None:
            return None
        return PlannedSuccessor(best.path, best.features, best.predictions, best.value, best.terminal,
                                choice.evaluated, choice.followed)

    def _continue(self, chosen):
        if not chosen:
            return ()
        observations = [self._next_observation(branch.features) for _, branch in chosen]
        states = self._rollout.advance(observations, [branch.parent_state for _, branch in chosen])
        return [_Trail(branch.path, branch.predictions, observation, state, effects, number)
                for (number, branch), observation, (state, effects) in zip(chosen, observations, states)]

    def _menu(self, actions):
        count = self._actions
        options = tuple(map(index, islice(actions, count + 1)))
        if len(set(options)) != len(options) or any(not 0 <= action < count for action in options):
            raise ValueError("each action menu must contain distinct valid action indices")
        return options

    def _next_observation(self, features):
        return features if self._observation is None else tuple(self._observation(features))

    def _expand(self, frontier, available, score, terminal, remaining):
        for parent in frontier:
            actions = self._menu(available(parent.observation, parent.path)) if callable(available) else available
            actions = actions[:remaining]
            if self._adapter is None:
                forecasts = self._predictor._effects_from_rates(parent.effects, actions, self._catalog)
            else:
                snapshot = self._adapter._capture(*parent.effects)
                forecasts = self._adapter._feature_rows(snapshot, actions)
            for action, features in zip(actions, forecasts):
                if not all(map(isfinite, features)):
                    raise FloatingPointError("predictor produced nonfinite features during planning")
                path = (*parent.path, action)
                value = float(score(features, path))
                if not isfinite(value):
                    raise ValueError("score must return a finite number")
                finished = terminal is not None and bool(terminal(features, path))
                predictions = (*parent.predictions, features)
                yield parent, _Branch(path, predictions, features, value, finished, parent.state)
            remaining -= len(actions)
            if remaining == 0:
                break

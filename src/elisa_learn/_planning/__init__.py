"""Bounded search through a successor predictor's imagined observations."""

from array import array
from contextlib import nullcontext
from heapq import heappop, heappush, nlargest
from itertools import islice
from math import isfinite
from operator import index
from threading import Lock
from typing import NamedTuple

from .._prediction._successor import _action_coefficients
from ._contingent import (ContingentDecision, ContingentPlan, ContingentSuccessorPlanner, ObservationBranch,
                          ObservationOutcome)
from ._rollout import _RolloutBatch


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
    state: tuple
    effects: tuple
    seen: tuple


class _Branch(NamedTuple):
    path: tuple
    predictions: tuple
    features: tuple
    value: float
    terminal: bool
    parent_state: tuple
    seen: tuple


def _score(branch):
    return branch.terminal, branch.value


class SuccessorPlanner:
    """Search a CPU successor predictor from its current batch-one state.

    The predictor must already have seen the current observation. A plan reads
    its parameters and membrane state, and writes only to planner-owned scratch.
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
        self._rollout = _RolloutBatch(model, width, predictor._timing, capture_hidden=adapter is not None)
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
                seen = () if self._state_key is None else (self._state_key(observed),)
                root = _Trail((), (), observed, start, effects, seen)
                if search == "beam":
                    return self._beam(root, available, score, steps, terminal, budget)
                return self._graph(root._replace(state=self._detach(root.state)), available, score, steps, terminal,
                                   budget)
        finally:
            self._lock.release()

    @staticmethod
    def _result(best, evaluated, imagined):
        if best is None:
            return None
        return PlannedSuccessor(best.path, best.features, best.predictions, best.value, best.terminal, evaluated, imagined)

    def _beam(self, root, available, score, horizon, terminal, budget):
        frontier = [root]
        evaluated = imagined = 0
        best = None
        for depth in range(horizon):
            candidates = self._expand(frontier, available, score, terminal, budget - evaluated)

            def counted():
                nonlocal evaluated
                for candidate in candidates:
                    evaluated += 1
                    if candidate is not None:
                        yield candidate

            branches = counted() if self._state_key is None else self._distinct(counted())
            beam = nlargest(self._width, branches, key=_score)
            if not beam:
                break
            best = beam[0]
            if best.terminal or evaluated == budget or depth + 1 == horizon:
                break
            frontier = self._continue(beam, detach=False)
            imagined += len(frontier)
        return self._result(best, evaluated, imagined)

    def _graph(self, root, available, score, horizon, terminal, budget):
        frontier = [root]
        # Queue entries share one immutable copy of their parent's membrane state.
        queued = []
        best_depth = {root.seen[0]: 0}
        evaluated = imagined = 0
        best = None
        while frontier:
            solved = None
            for branch in self._expand(frontier, available, score, terminal, budget - evaluated):
                evaluated += 1
                if branch is None:
                    continue
                if branch.terminal:
                    if solved is None or (len(branch.path), -branch.value) < (len(solved.path), -solved.value):
                        solved = branch
                    continue
                if best is None or branch.value > best.value:
                    best = branch
                depth = len(branch.path)
                key = branch.seen[-1]
                if depth < horizon and depth < best_depth.get(key, horizon):
                    best_depth[key] = depth
                    heappush(queued, (depth - branch.value, evaluated, branch))
            if solved is not None:
                return self._result(solved, evaluated, imagined)
            if evaluated == budget:
                break
            batch = []
            while queued and len(batch) < self._width:
                _, _, candidate = heappop(queued)
                if best_depth[candidate.seen[-1]] == len(candidate.path):
                    batch.append(candidate)
            if not batch:
                break
            frontier = self._continue(batch, detach=True)
            imagined += len(frontier)
        return self._result(best, evaluated, imagined)

    @staticmethod
    def _detach(state):
        return tuple(array("f", layer) for layer in state)

    def _continue(self, branches, *, detach):
        observations = [self._next_observation(candidate.features) for candidate in branches]
        states = self._rollout.advance(observations, [candidate.parent_state for candidate in branches])
        return [_Trail(candidate.path, candidate.predictions, observation, self._detach(state) if detach else state,
                       effects, candidate.seen)
                for candidate, observation, (state, effects) in zip(branches, observations, states)]

    @staticmethod
    def _distinct(branches):
        best = {}
        for branch in branches:
            key = branch.seen[-1]
            previous = best.get(key)
            if previous is None or _score(branch) > _score(previous):
                best[key] = branch
        return best.values()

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
                if self._state_key is None:
                    yield _Branch(path, predictions, features, value, finished, parent.state, ())
                    continue
                key = self._state_key(features)
                yield (None if key in parent.seen and not finished
                       else _Branch(path, predictions, features, value, finished, parent.state, (*parent.seen, key)))
            remaining -= len(actions)
            if remaining == 0:
                break

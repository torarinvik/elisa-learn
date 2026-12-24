"""Finite-horizon planning with explicit uncertain successor observations."""

from __future__ import annotations

from array import array
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_double,
    c_int32,
    c_int64,
    c_uint64,
    c_void_p,
    memmove,
)
from functools import lru_cache
from itertools import islice
from math import isfinite
from operator import index
from threading import Lock
from typing import TYPE_CHECKING, Any, NamedTuple, SupportsIndex, Union

from .._library_binding import address, explained, functions, lent
from .._listener import LISTENER, Listener
from .._prediction._learning_rules import SuccessorRule, rule_of
from ..networks._native_fit import network_to_read

# A plan branch without a decision, and more steps or forecasts than any search takes.
_NOTHING, _MOST = 2 ** 64 - 1, 2 ** 62
_NONFINITE, _SETTING = 2, 11


class ObservationOutcome(NamedTuple):
    """A possible visible successor, its likelihood and immediate utility."""

    observation: tuple[float, ...]
    probability: float
    reward: float = 0.0
    terminal: bool = False


class ObservationBranch(NamedTuple):
    """A continuation conditioned on one visible outcome."""

    observation: tuple[float, ...]
    probability: float
    posterior: tuple[float, ...]
    terminal: bool
    decision: ContingentDecision | None


class ContingentDecision(NamedTuple):
    """One action with a separate continuation for each possible observation."""

    action: int
    expected_reward: float
    branches: tuple[ObservationBranch, ...]

    def after(self, observation: Iterable[float], *, terminal: bool = False) -> ObservationBranch | None:
        """Find the branch for an actual observation, or return None for an unmodeled outcome."""
        observed = tuple(observation)
        return next((branch for branch in self.branches
                     if branch.observation == observed and branch.terminal == terminal), None)


class ContingentPlan(NamedTuple):
    """A decision tree and the work spent building it."""

    decision: ContingentDecision
    completed_depth: int
    evaluations: int
    imagined_steps: int
    distinct_forecasts: int


class _Outcome(Structure):
    """`ElisaLearnVisibleOutcome`."""

    _fields_ = [("probability", c_double), ("reward", c_double), ("terminal", c_uint64)]


class _Hypothesis(Structure):
    """`ElisaLearnHypothesis`."""

    _fields_ = [*((name, kind) for part in ("counts", "cells", "catalog", "correction_counts", "correction_values")
                  for name, kind in ((part, c_void_p), (part + "_length", c_uint64))),
                ("rule", SuccessorRule), ("features", c_uint64)]


class _Decision(Structure):
    """`ElisaLearnDecision`."""

    _fields_ = [("action", c_uint64), ("expected", c_double), ("first", c_uint64), ("count", c_uint64)]


class _Branch(Structure):
    """`ElisaLearnBranch`."""

    _fields_ = [("observation", c_uint64), ("probability", c_double), ("terminal", c_uint64), ("decision", c_uint64)]


class _Tree(Structure):
    """`ElisaLearnContingentPlan`."""

    _fields_ = [("decisions", POINTER(_Decision)), ("branches", POINTER(_Branch)), ("posteriors", POINTER(c_double)),
                ("root", c_uint64), ("depth", c_uint64), ("evaluations", c_uint64)]


_NUMBERS, _REALS = POINTER(c_uint64), POINTER(c_double)


class _Planned(Structure):
    """`ElisaLearnOutcomePlan`."""

    _fields_ = [("plan", _Tree), ("observations", _REALS), ("forecasts", c_uint64), ("imagined", c_uint64)]


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from ctypes import _Pointer

    from .._prediction._successor import SuccessorPredictor

    # The actions to choose from, or how to tell them from what is seen.
    Choose = Callable[[tuple[float, ...]], Iterable[SupportsIndex]]
    Menu = Union[Iterable[SupportsIndex], Choose]
    Choosing = Union[tuple[int, ...], Choose]
    # What a hypothesis, an action and its forecast may lead to.
    Decoder = Callable[[int, int, tuple[float, ...]], Iterable["ObservationOutcome"]]


class _Callbacks(Structure):
    """`ElisaLearnOutcomeJudge`."""

    _fields_ = [("context", c_void_p),
                ("possible", CFUNCTYPE(c_int64, c_void_p, _REALS, _NUMBERS)),
                ("outcomes", CFUNCTYPE(c_int64, c_void_p, c_uint64, c_uint64, _REALS, POINTER(_Outcome), _REALS)),
                ("look", CFUNCTYPE(c_int64, c_void_p, c_uint64, _REALS, _REALS)),
                ("planned", CFUNCTYPE(None, c_void_p, POINTER(_Planned)))]


# The callbacks after the context that they are handed.
_KINDS: Any = _Callbacks._fields_[1:]


class _Rule(Structure):
    """`ElisaLearnContingentRule`."""

    _fields_ = [(name, c_uint64) for name in ("actions", "outcomes", "horizon", "budget")] + [("discount", c_double)]


class _Judge:
    """Answers what the library's search asks a caller's own functions. What one of those raises ends the search.

    To the library an observation is one number, which stands for a tuple of any length here."""

    def __init__(self, planner: ContingentSuccessorPlanner, menu: Choosing, outcomes: Decoder) -> None:
        self._planner, self._menu, self._decode = planner, menu, outcomes
        self._numbers: dict[tuple[float, ...], int] = {}
        self._seen: list[tuple[float, ...]] = []
        self.error: BaseException | None = None
        self.plan: ContingentPlan | None = None
        self.callbacks = _Callbacks(None, *(kind(self._careful(work)) for (_, kind), work in zip(
            _KINDS, (self._possible, self._outcomes, self._look, self._planned))))

    def _careful(self, work: Callable[..., int | None]) -> Callable[..., int | None]:
        def called(_: int | None, *arguments: object) -> int | None:
            try:
                return work(*arguments)
            except BaseException as error:  # noqa: BLE001 - raised again once the search has ended
                self.error = error
                return -1

        return called

    def number(self, observation: Iterable[float]) -> int:
        """Equal observations have one number."""
        seen = _finite_vector(observation)
        number = self._numbers.setdefault(seen, len(self._seen))
        if number == len(self._seen):
            self._seen.append(seen)
        return number

    def _possible(self, observation: _Pointer[c_double], actions: _Pointer[c_uint64]) -> int:
        menu = self._menu
        if callable(menu):
            menu = self._planner._menu(menu(self._seen[int(observation[0])]))
        memmove(actions, array("Q", menu).tobytes(), 8 * len(menu))
        return len(menu)

    def _outcomes(self, slot: int, action: int, features: _Pointer[c_double], found: _Pointer[_Outcome],
                  observations: _Pointer[c_double]) -> int:
        planner = self._planner
        forecast = tuple(features[:planner._predictors[slot]._feature_width])
        distribution = tuple(islice(self._decode(slot, action, forecast), planner._limit + 1))
        if not 1 <= len(distribution) <= planner._limit:
            raise ValueError("the outcome decoder exceeded max_outcomes or supplied no outcome")
        for place, outcome in enumerate(distribution):
            probability, reward = float(outcome.probability), float(outcome.reward)
            if not (0.0 <= probability <= 1.0 and isfinite(reward)):
                raise ValueError("outcomes require finite rewards and probabilities in [0, 1]")
            observations[place] = self.number(outcome.observation)
            found[place] = _Outcome(probability, reward, bool(outcome.terminal))
        return len(distribution)

    def _look(self, slot: int, observation: _Pointer[c_double], inputs: _Pointer[c_double]) -> int:
        encode, seen = self._planner._observation, self._seen[int(observation[0])]
        packed = array("d", seen if encode is None else _finite_vector(encode(slot, seen)))
        if len(packed) != self._planner._predictors[slot].network._layers[0].inputs:
            raise ValueError("imagined observations must match the predictor's inputs")
        memmove(inputs, packed.tobytes(), 8 * len(packed))
        return 0

    def _planned(self, plan: _Pointer[_Planned]) -> None:
        found, slots = plan.contents, len(self._planner._predictors)
        made = found.plan
        decisions: dict[int, ContingentDecision] = {}

        def branch(place: int) -> ObservationBranch:
            led = made.branches[place]
            posterior = tuple(made.posteriors[place * slots:(place + 1) * slots])
            return ObservationBranch(self._seen[int(found.observations[led.observation])], led.probability, posterior,
                                     bool(led.terminal), decision(led.decision))

        def decision(number: int) -> ContingentDecision | None:
            if number != _NOTHING and number not in decisions:
                chosen = made.decisions[number]
                decisions[number] = ContingentDecision(
                    chosen.action, chosen.expected, tuple(map(branch, range(chosen.first, chosen.first + chosen.count))))
            return decisions.get(number)

        root = decision(made.root)
        assert root is not None  # as a plan has a decision to start with
        self.plan = ContingentPlan(root, made.depth, made.evaluations, found.imagined, found.forecasts)


class ContingentSuccessorPlanner:
    """Plan over alternative EVLE states and their action-conditioned observations.

    Each batch-one CPU predictor represents a hypothesis and has already seen
    the current observation. An outcome decoder supplies the probabilities of
    possible visible observations given one hypothesis and action. Search
    weights rewards by those probabilities and can choose a different
    continuation after each visible result. It never advances a live predictor.
    """

    def __init__(self, predictors: Iterable[SuccessorPredictor], *, max_outcomes: SupportsIndex = 4,
                 to_observation: Callable[[int, tuple[float, ...]], Iterable[float]] | None = None) -> None:
        self._predictors = tuple(predictors)
        limit = index(max_outcomes)
        if not self._predictors or limit < 1:
            raise ValueError("supply at least one predictor and a positive max_outcomes")
        models = tuple(predictor.network for predictor in self._predictors)
        if len({id(model) for model in models}) != len(models):
            raise ValueError("each hypothesis needs its own live predictor state")
        if any(model.device != "cpu" or model._layers[0].batch != 1 for model in models):
            raise ValueError("each hypothesis needs a batch-one CPU predictor")
        self._actions = self._predictors[0]._actions
        if any(predictor._actions != self._actions for predictor in self._predictors):
            raise ValueError("predictors must share the same action menu")
        if to_observation is not None and not callable(to_observation):
            raise TypeError("to_observation must be callable")
        self._limit = limit
        self._observation = to_observation
        self._lock = Lock()

    def plan(self, observation: Iterable[float], probabilities: Iterable[float], actions: Menu, outcomes: Decoder, *,
             horizon: SupportsIndex, max_evaluations: SupportsIndex, discount: float = 1.0) -> ContingentPlan | None:
        """Build the best policy at the deepest fully evaluated horizon.

        actions is a collection of action IDs or a function of the visible
        observation. outcomes receives (hypothesis_index, action, forecast)
        and returns up to max_outcomes ObservationOutcome values. Each
        distribution must sum to one. Hypotheses with zero prior are skipped.
        Callbacks must return consistent results for identical inputs within
        a plan. Encode any visible reward evidence into the observation key.
        """
        depth, budget = index(horizon), index(max_evaluations)
        discount = float(discount)
        if min(depth, budget) < 1 or not 0.0 <= discount <= 1.0:
            raise ValueError("horizon and max_evaluations must be positive and discount must be in [0, 1]")
        prior = tuple(float(weight) for weight in probabilities)
        if (len(prior) != len(self._predictors) or not all(isfinite(weight) and weight >= 0 for weight in prior)
                or not any(prior)):
            raise ValueError("probabilities must provide a nonnegative prior over all hypotheses")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("this planner already has an active search")
        try:
            judge = _Judge(self, actions if callable(actions) else self._menu(actions), outcomes)
            held: list[object] = []
            hypotheses = (_Hypothesis * len(prior))(*(_hypothesis(predictor, held) for predictor in self._predictors))
            rule = _Rule(self._actions, self._limit, min(depth, _MOST), min(budget, _MOST), discount)
            first = array("d", (judge.number(observation),))
            listener = Listener()
            status = _library()["plan"](byref(rule), hypotheses, len(hypotheses), *lent(first, c_double, "d"),
                                        *lent(array("d", prior), c_double, "d"), byref(judge.callbacks), listener.lent())
            listener.raise_failure(judge.error)
            if status == _NONFINITE:
                raise FloatingPointError("predictor produced nonfinite features during planning")
            if status:
                raise ValueError("outcome probabilities must sum to one for each hypothesis" if status == _SETTING
                                 else explained(status))
            return judge.plan
        finally:
            self._lock.release()

    def _menu(self, actions: Iterable[SupportsIndex]) -> tuple[int, ...]:
        options = tuple(map(index, islice(actions, self._actions + 1)))
        if len(set(options)) != len(options) or any(not 0 <= value < self._actions for value in options):
            raise ValueError("each action menu must contain distinct valid action indices")
        return options


def _hypothesis(predictor: SuccessorPredictor, held: list[object]) -> _Hypothesis:
    """A predictor as the library takes it. `held` keeps its numbers where they are until the call is over."""
    if any(layer.backward_weights is not None for layer in predictor.network._layers):
        raise ValueError("planning expects a forward-only successor predictor")
    network = network_to_read(predictor.network)
    held.append(network)
    return _Hypothesis(*address(network._counts, held), *address(network._cells, held), *address(predictor._wide_catalog, held),
                       None, 0, None, 0, rule_of(predictor._timing), predictor._feature_width)


@lru_cache(maxsize=1)
def _library() -> dict[str, Callable[..., int]]:
    return functions("outcome_", {"plan": (POINTER(_Rule), POINTER(_Hypothesis), c_uint64, _REALS, c_uint64, _REALS, c_uint64,
                                           POINTER(_Callbacks), LISTENER)}, c_int32)


def _finite_vector(observation: Iterable[float]) -> tuple[float, ...]:
    values = tuple(observation)
    if not all(map(isfinite, values)):
        raise ValueError("observations must contain finite values")
    return values

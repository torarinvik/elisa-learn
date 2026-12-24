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
    sizeof,
)
from functools import lru_cache
from itertools import islice
from math import isfinite
from operator import index
from threading import Lock
from typing import TYPE_CHECKING, Any, NamedTuple, SupportsIndex, TypeVar, Union

from .._library_binding import explained, functions, lent
from .._listener import LISTENER, Listener
from ._rollout import _RolloutBatch

# A plan branch without a decision, and more steps or forecasts than any search takes.
_NOTHING, _MOST = 2 ** 64 - 1, 2 ** 62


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
    """`ElisaLearnOutcome`."""

    _fields_ = [("observation", c_uint64), ("probability", c_double), ("reward", c_double), ("terminal", c_uint64)]


class _Decision(Structure):
    """`ElisaLearnDecision`."""

    _fields_ = [("action", c_uint64), ("expected", c_double), ("first", c_uint64), ("count", c_uint64)]


class _Branch(Structure):
    """`ElisaLearnBranch`."""

    _fields_ = [("observation", c_uint64), ("probability", c_double), ("terminal", c_uint64), ("decision", c_uint64)]


class _Planned(Structure):
    """`ElisaLearnContingentPlan`."""

    _fields_ = [("decisions", POINTER(_Decision)), ("branches", POINTER(_Branch)), ("posteriors", POINTER(c_double)),
                ("root", c_uint64), ("depth", c_uint64), ("evaluations", c_uint64)]


_NUMBERS = POINTER(c_uint64)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from ctypes import _Pointer, Array

    from .._prediction._successor import SuccessorPredictor
    from ._rollout import Imagined

    # The actions to choose from, or how to tell them from what is seen.
    Choose = Callable[[tuple[float, ...]], Iterable[SupportsIndex]]
    Menu = Union[Iterable[SupportsIndex], Choose]
    Choosing = Union[tuple[int, ...], Choose]
    # What a hypothesis, an action and its forecast may lead to.
    Decoder = Callable[[int, int, tuple[float, ...]], Iterable["ObservationOutcome"]]

Thing = TypeVar("Thing")


class _Callbacks(Structure):
    """`ElisaLearnForesight`."""

    _fields_ = [("context", c_void_p),
                ("menu", CFUNCTYPE(c_int64, c_void_p, c_uint64, _NUMBERS)),
                ("outcomes", CFUNCTYPE(c_int64, c_void_p, c_uint64, c_uint64, c_uint64, POINTER(_Outcome))),
                ("advance", CFUNCTYPE(c_int64, c_void_p, c_uint64, c_uint64, _NUMBERS, c_uint64, _NUMBERS)),
                ("planned", CFUNCTYPE(None, c_void_p, POINTER(_Planned)))]


# The callbacks after the context that they are handed.
_KINDS: Any = _Callbacks._fields_[1:]


class _Rule(Structure):
    """`ElisaLearnContingentRule`."""

    _fields_ = [(name, c_uint64) for name in ("actions", "outcomes", "horizon", "budget")] + [("discount", c_double)]


class _Numbered(dict[Thing, int]):
    """Numbers things from zero in the order they are first asked for, equal ones alike."""

    def __init__(self) -> None:
        self.things: list[Thing] = []

    def __missing__(self, thing: Thing) -> int:
        self.things.append(thing)
        self[thing] = number = len(self.things) - 1
        return number


class _Foresight:
    """Answers what the library's search asks: what predictors foresee, which stay as they are, and what a caller's own
    functions make of it. What one of those raises ends the search."""

    def __init__(self, planner: ContingentSuccessorPlanner, menu: Choosing, outcomes: Decoder) -> None:
        self._planner, self._menu, self._decode = planner, menu, outcomes
        self.observations: _Numbered[tuple[float, ...]] = _Numbered()
        self.states: _Numbered[Imagined] = _Numbered()
        self._forecasts: dict[tuple[int, tuple[float, ...], int], Array[_Outcome]] = {}
        self._transitions: dict[tuple[int, int, tuple[float, ...]], int] = {}
        self._imagined = 0
        self.error: BaseException | None = None
        self.plan: ContingentPlan | None = None
        self.callbacks = _Callbacks(None, *(kind(self._careful(work)) for (_, kind), work in zip(
            _KINDS, (self._possible, self._outcomes, self._advance, self._planned))))

    def _careful(self, work: Callable[..., int | None]) -> Callable[..., int | None]:
        def called(_: int | None, *arguments: object) -> int | None:
            try:
                return work(*arguments)
            except BaseException as error:  # noqa: BLE001 - raised again once the search has ended
                self.error = error
                return -1

        return called

    def _possible(self, observation: int, actions: _Pointer[c_uint64]) -> int:
        menu = self._menu
        if callable(menu):
            menu = self._planner._menu(menu(self.observations.things[observation]))
        memmove(actions, array("Q", menu).tobytes(), 8 * len(menu))
        return len(menu)

    def _outcomes(self, slot: int, state: int, action: int, found: _Pointer[_Outcome]) -> int:
        planner, rates = self._planner, self.states.things[state].activity
        # Two states can give the same forecast.
        key = slot, rates, action
        if key not in self._forecasts:
            forecast, = planner._predictors[slot]._effects_from_rates(rates, (action,))
            if not all(map(isfinite, forecast)):
                raise FloatingPointError("predictor produced nonfinite features during planning")
            distribution = tuple(islice(self._decode(slot, action, forecast), planner._limit + 1))
            if not 1 <= len(distribution) <= planner._limit:
                raise ValueError("the outcome decoder exceeded max_outcomes or supplied no outcome")
            self._forecasts[key] = (_Outcome * len(distribution))(*(
                _Outcome(self.observations[_finite_vector(outcome.observation)], float(outcome.probability),
                         float(outcome.reward), bool(outcome.terminal)) for outcome in distribution))
        outcomes = self._forecasts[key]
        memmove(found, outcomes, sizeof(outcomes))
        return len(outcomes)

    def _advance(self, slot: int, state: int, observations: _Pointer[c_uint64], count: int,
                 states: _Pointer[c_uint64]) -> int:
        encode, parent = self._planner._observation, self.states.things[state].state
        visible = [self.observations.things[number] for number in observations[:count]]
        # Two observations can look the same to a predictor.
        requested = visible if encode is None else [_finite_vector(encode(slot, seen)) for seen in visible]
        missing = [inputs for inputs in dict.fromkeys(requested) if (slot, state, inputs) not in self._transitions]
        if missing:
            reached = self._planner._rollouts[slot].advance(missing, [parent] * len(missing))
            self._imagined += len(reached)
            self._transitions.update(((slot, state, inputs), self.states[to]) for inputs, to in zip(missing, reached))
        memmove(states, array("Q", [self._transitions[slot, state, inputs] for inputs in requested]).tobytes(), 8 * count)
        return 0

    def _planned(self, plan: _Pointer[_Planned]) -> None:
        made, slots = plan.contents, len(self._planner._predictors)
        decisions: dict[int, ContingentDecision] = {}

        def branch(place: int) -> ObservationBranch:
            found = made.branches[place]
            posterior = tuple(made.posteriors[place * slots:(place + 1) * slots])
            return ObservationBranch(self.observations.things[found.observation], found.probability, posterior,
                                     bool(found.terminal), decision(found.decision))

        def decision(number: int) -> ContingentDecision | None:
            if number != _NOTHING and number not in decisions:
                found = made.decisions[number]
                decisions[number] = ContingentDecision(
                    found.action, found.expected, tuple(map(branch, range(found.first, found.first + found.count))))
            return decisions.get(number)

        root = decision(made.root)
        assert root is not None  # as a plan has a decision to start with
        self.plan = ContingentPlan(root, made.depth, made.evaluations, self._imagined, len(self._forecasts))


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
        self._rollouts = tuple(_RolloutBatch(model, predictor._timing)
                               for model, predictor in zip(models, self._predictors))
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
            started = [rollout.start() if weight else None for rollout, weight in zip(self._rollouts, prior)]
            foresight = _Foresight(self, actions if callable(actions) else self._menu(actions), outcomes)
            states = array("Q", [0 if state is None else foresight.states[state] for state in started])
            rule = _Rule(self._actions, self._limit, min(depth, _MOST), min(budget, _MOST), discount)
            first = foresight.observations[_finite_vector(observation)]
            listener = Listener()
            status = _library()["plan_heard"](byref(rule), byref(foresight.callbacks), first, *lent(states, c_uint64, "Q"),
                                              *lent(array("d", prior), c_double, "d"), listener.lent())
            listener.raise_failure(foresight.error)
            if status:
                raise ValueError(_REFUSALS.get(status) or explained(status))
            return foresight.plan
        finally:
            self._lock.release()

    def _menu(self, actions: Iterable[SupportsIndex]) -> tuple[int, ...]:
        options = tuple(map(index, islice(actions, self._actions + 1)))
        if len(set(options)) != len(options) or any(not 0 <= value < self._actions for value in options):
            raise ValueError("each action menu must contain distinct valid action indices")
        return options


_REFUSALS = {2: "outcomes require finite rewards and probabilities in [0, 1]",
             11: "outcome probabilities must sum to one for each hypothesis"}


@lru_cache(maxsize=1)
def _library() -> dict[str, Callable[..., int]]:
    views = POINTER(c_uint64), c_uint64, POINTER(c_double), c_uint64
    return functions("contingent_", {"plan_heard": (POINTER(_Rule), POINTER(_Callbacks), c_uint64, *views, LISTENER)}, c_int32)


def _finite_vector(observation: Iterable[float]) -> tuple[float, ...]:
    values = tuple(observation)
    if not all(map(isfinite, values)):
        raise ValueError("observations must contain finite values")
    return values

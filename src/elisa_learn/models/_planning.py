"""Planning over what learned world models believe."""

from __future__ import annotations

from array import array
from ctypes import CFUNCTYPE, Structure, addressof, byref, c_char, c_double, c_int32, c_uint32, c_uint64, c_void_p, memmove
from itertools import chain
from typing import TYPE_CHECKING, Any, Final, NamedTuple, SupportsIndex

from .._credit._buffers import flat, frames_view
from .._handles import Handle, done
from .._library_calls import fields, in_pieces, lend, quick, sizing, whole
from .._random_state import random_state
from ..estimation._estimators import MixtureEstimator
from ..networks._resident import finished
from ._world_model import Imagined, WorldModel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .._types import FilePath, Numbers, Seed
    from ._world_model import PlanSteps

# What the search answers where a plan's score is not a number, and where the models do not fit each other.
_NOT_A_NUMBER, _UNFIT = 2, 1
# How many rounds the first native call takes, as one may be long.
_FIRST_ROUNDS: Final = 4


class Plan(NamedTuple):
    """What BeliefPlanner.plan() chose: its actions, how good they look, and what each model expects to see."""

    actions: list[int] | list[list[float]]
    score: float
    expected: list[list[tuple[float, ...]]]


class _Rule(Structure):
    """`ElisaLearnPlanRule`."""

    _fields_ = [*fields(c_uint64, "steps", "width", "candidates", "elite"),
                *fields(c_uint32, "choosing", "reserved")]


class _Worth(Structure):
    """`ElisaLearnPlanWorth`."""

    _fields_ = [*fields(c_double, "gamma", "caution", "curiosity"), ("features", c_uint64)]


class _PlannerRule(Structure):
    """`ElisaLearnPlannerRule`."""

    _fields_ = [*fields(c_double, "gamma", "caution", "curiosity", "switching"), *fields(c_uint32, "valued", "reserved")]


class _World(Structure):
    """`ElisaLearnWorld`, which is all zeros for a model that is not one of the library's."""

    _fields_ = [("counts", c_void_p), ("count_length", c_uint64), ("cells", c_void_p), ("cell_length", c_uint64),
                ("memory", c_void_p), ("memory_length", c_uint64), *fields(c_double, "dt", "tau_m", "tau_r"),
                ("threads", c_uint32), ("reserved", c_uint32)]


class _Callbacks(Structure):
    """`ElisaLearnPlanJudge`."""

    _fields_ = [("context", c_void_p), ("foresee", CFUNCTYPE(c_int32, c_void_p, c_uint64, *[c_void_p] * 6)),
                ("value", CFUNCTYPE(c_int32, c_void_p, c_uint64, *[c_void_p] * 5)), ("valued", c_uint32),
                ("reserved", c_uint32)]


def _own(model: object) -> bool:
    """Whether the library knows what a model imagines, which a caller may have replaced."""
    return getattr(getattr(model, "imagine", None), "__func__", None) is WorldModel.imagine


class BeliefPlanner:
    """Plan with one or several world models, each trusted by how well it has expected what came.

    A plan's score is the reward it is expected to bring, each step's
    discounted by gamma and by the chance that the episode is over; less
    `caution` times how unsure the models are of what it would lead to; plus
    `curiosity` times how much they disagree about it, which is what doing it
    would teach. score(imagined), if given, replaces the reward: it returns a
    number for every plan from a model's Imagined.

    Plans are drawn at random and then, round by round, like the best so far.

    A model of the caller's own has predict() and correct(), as every
    estimator, and imagine(plans), which returns an Imagined. To plan, one
    needs a model of either kind that says its observation_width.

    The library keeps the planner: how far it trusts each model, the state of
    its random numbers and the settings, which save() writes to a file.
    """

    def __init__(self, models: Iterable[WorldModel], *, gamma: float = 0.95, caution: float = 0.0,
                 curiosity: float = 0.0, score: Callable[[Imagined], Iterable[float]] | None = None,
                 switch: float = 0.0, seed: Seed = 0) -> None:
        self.models: list[WorldModel] = list(models)
        self.belief: MixtureEstimator = MixtureEstimator(self.models, switch=switch)
        self._score = score
        self._hold(self._opened(random_state(seed), _PlannerRule(gamma, caution, curiosity, switch, score is not None)))

    def _opened(self, random: array[float], rule: _PlannerRule) -> Handle:
        return Handle("planner", *lend(array("d", self.belief._trust)), *lend(random), byref(rule), how="over")

    def _hold(self, planner: Handle) -> None:
        """Go by this planner of the library's, whose trust is that of `belief`."""
        self._planner = planner
        trust, self._random = planner.lent("dd")
        self.belief._share_trust(trust)

    @property
    def _rule(self) -> _PlannerRule:
        rule = _PlannerRule()
        done(quick("planner_rule")(self._planner.number, byref(rule)))
        return rule

    def _change(self, name: str, value: float) -> None:
        rule = self._rule
        setattr(rule, name, value)
        done(quick("planner_change")(self._planner.number, byref(rule)))

    @property
    def gamma(self) -> float:
        """How much a reward counts that comes a step later."""
        return self._rule.gamma

    @gamma.setter
    def gamma(self, value: float) -> None:
        self._change("gamma", value)

    @property
    def caution(self) -> float:
        """How much it costs a plan that the models are unsure of what it would lead to."""
        return self._rule.caution

    @caution.setter
    def caution(self, value: float) -> None:
        self._change("caution", value)

    @property
    def curiosity(self) -> float:
        """How much it counts for a plan that the models disagree about it."""
        return self._rule.curiosity

    @curiosity.setter
    def curiosity(self, value: float) -> None:
        self._change("curiosity", value)

    def __getstate__(self) -> dict[str, Any]:
        rule = self._rule
        return {"models": self.models, "belief": self.belief, "_score": self._score, "_random": array("d", self._random),
                "gamma": rule.gamma, "caution": rule.caution, "curiosity": rule.curiosity}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.models, self.belief, self._score = state["models"], state["belief"], state["_score"]
        self._hold(self._opened(state["_random"], _PlannerRule(state["gamma"], state["caution"], state["curiosity"],
                                                              self.belief._switch, self._score is not None)))

    def save(self, path: FilePath) -> None:
        """Keep in a file how far each model is trusted, the random numbers and the settings. Save the models by themselves."""
        self._planner.save(path)

    def load(self, path: FilePath) -> None:
        """Go on as save() wrote it of a planner with as many models, in the same order, and a score if that had one."""
        planner = Handle.load("planner", path)
        if len(planner.lent("dd")[0]) != len(self.models):
            raise ValueError(f"the file is not about {len(self.models)} models")
        rule = _PlannerRule()
        done(quick("planner_rule")(planner.number, byref(rule)))
        if bool(rule.valued) != (self._score is not None):
            raise ValueError("only one of the two planners goes by a score of the caller's own")
        self._hold(planner)
        self.belief._switch = rule.switching

    def predict(self, action: SupportsIndex | Iterable[float] | None = None, dt: float = 1.0) -> None:
        """Tell every model what is being done."""
        self.belief.predict(action, dt)

    def correct(self, observation: Numbers | None) -> float:
        """Tell every model what was observed, and trust each by how far it expected that."""
        return self.belief.correct(observation)

    def plan(self, steps: int, *, candidates: int = 64, rounds: int = 3, keep: float = 0.15) -> Plan:
        """The best plan of so many steps that was found."""
        kind = self.models[0].actions
        if min(steps, candidates, rounds) < 1:
            raise ValueError("a plan needs at least one step, one candidate and one round")
        rule = _Rule(steps, kind.width, candidates, max(1, round(candidates * keep)), kind.discrete)
        state = array("d", bytes(8 * sizing("plans_cells")(byref(rule))))
        finished(quick("plans_begin")(*lend(state), byref(rule)))
        features = next(width for model in self.models if (width := getattr(model, "observation_width", None)) is not None)
        judge = _Judge(self, rule, features)
        search, given = quick("worlds_plan"), (*judge.models, *lend(self.belief._trust), *lend(state), *lend(self._random))
        choices, vectors = array("I", bytes(4 * steps * kind.discrete)), array("d", bytes(8 * steps * kind.width * (not kind.discrete)))
        score, means = array("d", [0.0]), array("f", bytes(4 * len(self.models) * steps * features))
        nothing, found = lend(array("d")) * 4, (*lend(choices), *lend(vectors), *lend(score), *lend(means))

        def taken(done: int, turns: int) -> int:
            judge.answered(search(*given, whole(turns), *judge.asked, *(found if done + turns == rounds else nothing)))
            return turns

        in_pieces(rounds, taken, _FIRST_ROUNDS)
        actions = _listed(choices, vectors, kind.width)
        # The library leaves out what a model of the caller's own expects.
        expected = [list(map(tuple, own if _own(model) else chain.from_iterable(model.imagine([actions]).observations.tolist())))
                    for model, own in zip(self.models, memoryview(means).cast("B").cast("f", (len(self.models), steps, features)).tolist())]
        return Plan(actions, score[0], expected)

    def scores(self, plans: Sequence[PlanSteps]) -> list[float]:
        """How good each plan looks."""
        totals = array("d", [0.0]) * len(plans)
        self.scores_into(plans, totals)
        return totals.tolist()

    def scores_into(self, plans: Sequence[PlanSteps], totals: array[float]) -> None:
        """Score each plan into a reusable double array, in candidate order."""
        count = len(plans)
        if not count or not isinstance(totals, array) or totals.typecode != "d" or len(totals) != count:
            raise ValueError("provide a double array with one score per plan")
        own = next(filter(_own, self.models), None)
        if own is None:
            # Only the callers' models know what the plans mean, and the first says how long they are.
            told = self.models[0].imagine(plans)
            steps, _, features = told.observations.shape  # type: ignore[misc]  # every view has a shape
            rule, done = _Rule(steps, 1, count, 1, 1), {"choices": array("I", bytes(4 * steps * count)), "vectors": array("d")}
        else:
            told, taken, features = None, own._in_turn([list(plan) for plan in plans]), own.observation_width
            size = len(taken["choices"]) or len(taken["vectors"]) // own.actions.width
            rule = _Rule(size // count, own.actions.width, count, 1, own.actions.discrete)
            done = {"choices": taken["choices"], "vectors": array("d", taken["vectors"])}
        judge = _Judge(self, rule, features, plans, told)
        judge.answered(quick("worlds_score")(*judge.models, *lend(self.belief._trust), byref(rule), *lend(done["choices"]),
                                             *lend(done["vectors"]), *judge.asked, *lend(totals)))


def _listed(choices: Sequence[int], vectors: Sequence[float], width: int) -> Any:  # noqa: ANN401 - indices or vectors
    """Actions as a caller takes them, from the library's."""
    if len(choices):
        return [choice - 1 for choice in choices]
    numbers = list(vectors)
    return [numbers[first:first + width] for first in range(0, len(numbers), width)]


class _Judge:
    """What the library asks of a planner's models and of its caller. What one of them raises ends the call."""

    def __init__(self, planner: BeliefPlanner, rule: _Rule, features: int, plans: Sequence[PlanSteps] | None = None,
                 told: Imagined | None = None) -> None:
        self._planner, self._rule, self._features, self._plans, self._told = planner, rule, features, plans, told
        self._shape = rule.steps, rule.candidates, features
        self._error: BaseException | None = None
        worlds = [_world(model) if _own(model) else _World() for model in planner.models]
        self._worlds = (_World * len(worlds))(*worlds)
        self.models = byref(self._worlds), whole(len(worlds))
        self._worth = _Worth(planner.gamma, planner.caution, planner.curiosity, features)
        judged = planner._score is not None or not all(map(_own, planner.models))
        self._callbacks = _Callbacks(None, *(kind(self._careful(work)) for (_, kind), work in zip(
            _Callbacks._fields_[1:3], (self._foresee, self._value))), planner._score is not None) if judged else None  # type: ignore[misc]
        self.asked = byref(self._worth), None if self._callbacks is None else byref(self._callbacks)

    def answered(self, status: int) -> None:
        if self._error is not None:
            raise self._error
        if status in (_NOT_A_NUMBER, _UNFIT):
            raise ValueError("a plan's score is not a number" if status == _NOT_A_NUMBER
                             else "models must agree on forecast dimensions")
        finished(status)

    def _careful(self, work: Callable[..., None]) -> Callable[..., int]:
        def called(_: int | None, *arguments: int) -> int:
            try:
                work(*arguments)
            except BaseException as error:  # noqa: BLE001 - raised again once the library has answered
                self._error = error
                return 1
            return 0

        return called

    def _foresee(self, place: int, choices: int | None, vectors: int | None, *rooms: int) -> None:
        """Put what a model of the caller's own expects of the plans where the library has room for it."""
        told, self._told = self._told, None
        if told is None:
            told = self._planner.models[place].imagine(self._listed(choices, vectors) if self._plans is None else self._plans)
        steps, plans, features = self._shape
        for part, room, shape in zip(told, rooms, ((steps, plans, features),) * 2 + ((steps, plans),) * 2):
            if part.shape != shape:
                raise ValueError("models must agree on forecast dimensions")
            memmove(room, flat(part).tobytes(), part.nbytes)

    def _listed(self, choices: int | None, vectors: int | None) -> list[Any]:
        """The plans of a round, one list of actions for each."""
        steps, plans, _ = self._shape
        width = self._rule.width
        chosen, numbers = _copy("I", choices, steps * plans), _copy("d", vectors, steps * plans * width)
        actions = _listed(chosen, numbers, width)
        return [actions[plan::plans] for plan in range(plans)]

    def _value(self, _: int, means: int, variances: int, rewards: int, ended: int, values: int) -> None:
        """Ask the caller what each plan is worth, by a copy of what a model expects that the caller may keep."""
        steps, plans, features = self._shape
        frames = steps * plans
        imagined = Imagined(*(frames_view(_copy("f", place, frames * features), self._shape) for place in (means, variances)),
                            *(frames_view(_copy("f", place, frames), (steps, plans)) for place in (rewards, ended)))
        worth = array("d", self._planner._score(imagined))  # type: ignore[misc]  # asked only where there is one
        if len(worth) != plans:
            raise ValueError("score must return one value per plan")
        memmove(values, worth.tobytes(), 8 * plans)


def _copy(kind: str, place: int | None, size: int) -> array[Any]:
    """So many numbers that the library lends, or none where it lends nothing."""
    values = array(kind)
    if place is not None:
        values.frombytes((c_char * (size * values.itemsize)).from_address(place))
    return values


def _world(model: WorldModel) -> _World:
    """Where a model's arrays lie, and how it integrates."""
    model._resident.lent()
    rule, native = model._rule, model._resident.native
    arrays = (addressof(c_char.from_buffer(values)) if part else len(values)
              for values in (native._counts, native._cells, model._memory) for part in (True, False))
    return _World(*arrays, rule.dt, rule.tau_m, rule.tau_r, rule.threads)

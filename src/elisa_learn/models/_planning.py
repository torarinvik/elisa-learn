"""Planning over what learned world models believe."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, NamedTuple, SupportsIndex

from .._credit._buffers import native_rows
from .._layers import _cpu_backend
from .._random_state import random_state
from ..estimation._estimators import MixtureEstimator
from ._world_model import WorldModel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .._types import LayerModel, LayerRecord, LentRecord, Numbers, Seed
    from ._buffers import Actions, Taken
    from ._world_model import Imagined, PlanSteps

# Where the native search keeps how good its best plan looks.
_SCORE = 6
# What a native search answers where a plan's score is not a number.
_NOT_A_NUMBER = 2


class Plan(NamedTuple):
    """What BeliefPlanner.plan() chose: its actions, how good they look, and what each model expects to see."""

    actions: list[int] | list[list[float]]
    score: float
    expected: list[list[tuple[float, ...]]]


class BeliefPlanner:
    """Plan with one or several world models, each trusted by how well it has expected what came.

    A plan's score is the reward it is expected to bring, each step's
    discounted by gamma and by the chance that the episode is over; less
    `caution` times how unsure the models are of what it would lead to; plus
    `curiosity` times how much they disagree about it, which is what doing it
    would teach. score(imagined), if given, replaces the reward: it returns a
    number for every plan from a model's Imagined.

    Plans are drawn at random and then, round by round, like the best so far.
    """
    gamma: float
    caution: float
    curiosity: float

    def __init__(self, models: Iterable[WorldModel], *, gamma: float = 0.95, caution: float = 0.0,
                 curiosity: float = 0.0, score: Callable[[Imagined], Iterable[float]] | None = None,
                 switch: float = 0.0, seed: Seed = 0) -> None:
        self.models: list[WorldModel] = list(models)
        self.belief: MixtureEstimator = MixtureEstimator(self.models, switch=switch)
        self.gamma, self.caution, self.curiosity, self._score = gamma, caution, curiosity, score
        self._random = random_state(seed)
        self._discounts = array("d")
        self._empty = array("d")
        # The scoring rule as last passed to Elisa, rebuilt when a setting or the width changes.
        self._known: tuple[float, float, float, int] | None = None
        self._rule: LentRecord = None

    def predict(self, action: SupportsIndex | Iterable[float] | None = None, dt: float = 1.0) -> None:
        """Tell every model what is being done."""
        self.belief.predict(action, dt)

    def correct(self, observation: Numbers | None) -> float:
        """Tell every model what was observed, and trust each by how far it expected that."""
        return self.belief.correct(observation)

    def plan(self, steps: int, *, candidates: int = 64, rounds: int = 3, keep: float = 0.15) -> Plan:
        """The best plan of so many steps that was found."""
        kind, backend = self.models[0].actions, _cpu_backend()
        if min(steps, candidates, rounds) < 1:
            raise ValueError("a plan needs at least one step, one candidate and one round")
        rule: LentRecord = {"steps": steps, "width": kind.width, "choosing": kind.discrete, "candidates": candidates,
                "elite": max(1, round(candidates * keep))}
        state = array("d", bytes(8 * backend.plan_search_cells(rule)))
        backend.plan_search_begin(state, rule)
        if self._score is None and all(getattr(model.imagine, "__func__", None) is WorldModel.imagine for model in self.models):
            self._search(state, rounds)
        else:
            self._search_by_calls(state, rounds, _Drawn(kind, steps, candidates))
        found = state[-steps * (1 if kind.discrete else kind.width):].tolist()
        actions = [int(choice) - 1 for choice in found] if kind.discrete else [
            found[first:first + kind.width] for first in range(0, len(found), kind.width)]
        expected = [[tuple(row[0]) for row in  # type: ignore[index]  # nested, as the view has three dimensions
                     model.imagine([actions]).observations.tolist()] for model in self.models]
        return Plan(actions, state[_SCORE], expected)

    def _search(self, state: array[float], rounds: int) -> None:
        """Take the rounds of a search in one native call, by models of this library and the reward they expect."""
        layers: list[LayerRecord] = []
        configured: list[LayerModel] = []
        worlds: LentRecord = []
        for model in self.models:
            own, settings, world = model._standing()
            layers += own
            configured += settings
            worlds.append(world)
        aim: LentRecord = {"gamma": self.gamma, "caution": self.caution, "curiosity": self.curiosity,
               "width": self.models[0].observation_width}
        outcome = _cpu_backend().search_worlds(layers, configured, worlds, self.belief._trust, state, self._random, rounds, aim)
        if outcome:
            raise ValueError("a plan's score is not a number" if outcome == _NOT_A_NUMBER
                             else "models must agree on forecast dimensions")

    def _search_by_calls(self, state: array[float], rounds: int, drawn: _Drawn) -> None:
        """The same where the caller scores the plans, or has a model of another kind."""
        backend, totals = _cpu_backend(), array("d", bytes(8 * drawn.candidates))
        for _ in range(rounds):
            backend.plan_search_draw(state, self._random, drawn.round)
            self._value([drawn.imagined(model) for model in self.models], totals)
            if not backend.plan_search_learn(state, drawn.round, totals):
                raise ValueError("a plan's score is not a number")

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
        self._value([model.imagine(plans) for model in self.models], totals)

    def _value(self, imagined: Sequence[Imagined], totals: array[float]) -> None:
        """Score each plan by what every model expects of it."""
        count, frames = len(totals), imagined[0].observations.shape
        steps, candidates, width = frames  # type: ignore[misc]  # every view has a shape
        if candidates != count:
            raise ValueError("each candidate needs a forecast")
        rows, score, values = (steps, candidates), self._score, self._empty
        forecasts: LentRecord = []
        for model in imagined:
            observations, variances, rewards, ended = model.observations, model.variances, model.rewards, model.ended
            if (observations.shape != frames or variances.shape != frames
                    or rewards.shape != rows or ended.shape != rows):
                raise ValueError("models must agree on forecast dimensions")
            if score is not None:
                values = array("d", score(model))
                if len(values) != count:
                    raise ValueError("score must return one value per plan")
            forecasts.append({"observations": native_rows(observations), "variances": native_rows(variances),
                              "rewards": native_rows(rewards), "ended": native_rows(ended), "values": values})
        if len(self._discounts) != steps:
            self._discounts = array("d", [0.0]) * steps
        settings = (self.gamma, self.caution, self.curiosity, width)
        if self._known != settings:
            self._rule = {"gamma": settings[0], "caution": settings[1], "curiosity": settings[2], "width": width}
            self._known = settings
        if not _cpu_backend().plan_scores(forecasts, self.belief._trust, self._rule, self._discounts, totals):
            raise ValueError("forecast dimensions do not match the plans")


class _Drawn:
    """The plans of one round, as the native search draws them, and what models expect of them."""

    def __init__(self, kind: Actions, steps: int, candidates: int) -> None:
        self._kind, self._steps, self.candidates = kind, steps, candidates
        size = steps * candidates
        self.round: LentRecord = {"choices": array("I", bytes(4 * size if kind.discrete else 0)),
                      "vectors": array("d", bytes(0 if kind.discrete else 8 * size * kind.width))}

    def imagined(self, model: WorldModel) -> Imagined:
        """What a model expects: one of this library reads the plans as they are, and any other gets lists."""
        if getattr(model.imagine, "__func__", None) is not WorldModel.imagine:
            return model.imagine(self._lists())
        taken: Taken = {"choices": self.round["choices"], "vectors": array("f", self.round["vectors"])}
        return model._imagined(taken, self.candidates, self._steps)

    def _lists(self) -> list[list[int]] | list[list[list[float]]]:
        if self._kind.discrete:
            taken = [choice - 1 for choice in self.round["choices"]]
        else:
            values, width = self.round["vectors"].tolist(), self._kind.width
            taken = [values[first:first + width] for first in range(0, len(values), width)]
        return [taken[plan::self.candidates] for plan in range(self.candidates)]

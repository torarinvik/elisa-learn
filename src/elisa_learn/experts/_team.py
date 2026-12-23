"""A team of learners that take turns."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal, SupportsIndex, TypedDict, Union

from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .._reward._actor_critic import ActionDecision, ActorCritic
    from .._types import NetworkFrames

    Learner = Union[ActorCritic, "ExpertTeam"]
    Sleep = Literal["freeze", "reset", "decay", "slow"]

# What the library asks of a learner that sleeps: to learn from the latest errors, and to look at the new observation.
_LEARN, _WATCH = 1, 2
# How many numbers come before how each expert sleeps.
_FIXED = 4


class _Report(TypedDict):
    """What a reward comes with, besides the streams."""
    terminated: bool
    truncated: bool
    environment: int
    elapsed: float


class ExpertTeam:
    """Let a router decide, step by step, which of several learners acts.

    experts choose among the same actions, and router among the experts, by
    its position. All are ActorCritics, and an expert may be an ExpertTeam
    itself. The router earns every reward too, less `price` times the
    `costs` of the expert that acted.

    An expert that is not acting sleeps, at almost no cost. Errors found
    meanwhile still teach what it did before, through its fading traces, so
    a reward that comes late finds it. `sleep` says what becomes of its
    network's activity, for all of them or by position:

    - "freeze": it wakes as it fell asleep.
    - "reset": it wakes at rest.
    - "decay": half of it is left after `half_life` steps asleep.
    - "slow": it watches on, at every `slowdown`th step.

    wake maps experts to functions of an observation. Where one returns
    True the router must choose among those that did.
    """
    experts: list[Learner]
    router: ActorCritic

    SLEEPS = ("freeze", "reset", "decay", "slow")

    def __init__(self, experts: Iterable[Learner], router: ActorCritic, *, sleep: Sleep | Iterable[Sleep] = "freeze",
                 half_life: float = 10.0, slowdown: int = 4, price: float = 0.0, costs: Sequence[float] | None = None,
                 wake: Mapping[int, Callable[[NetworkFrames], object]] | None = None, environments: int = 1) -> None:
        self.experts, self.router = list(experts), router
        count = len(self.experts)
        self._sleep = [sleep] * count if isinstance(sleep, str) else list(sleep)
        if len(self._sleep) != count or any(way not in self.SLEEPS for way in self._sleep):
            raise ValueError(f"sleep must be one of {', '.join(self.SLEEPS)}, or one for each expert")
        if not half_life > 0.0 or slowdown < 1:
            raise ValueError("half_life must be positive and slowdown at least one")
        if router.choices != count or len({expert.choices for expert in self.experts}) != 1:
            raise ValueError("the router must choose among the experts, and they among the same actions")
        self._costs = [price * cost for cost in (costs or [1.0] * count)]
        if len(self._costs) != count:
            raise ValueError("costs must have a number for each expert")
        self._wake = dict(wake or {})
        self._seen: list[NetworkFrames | None] = [None] * environments
        # Who acts in every environment and how long the others have slept, which the library follows.
        self._cells = array("d", bytes(8 * (_FIXED + 2 * count + environments * (2 * count + 1))))
        self._calls = array("I", bytes(4 * count))
        # How often each expert acted, once a caller has asked for the list.
        self._shown: list[int] | None = None
        if not _cpu_backend().begin_turns(self._cells, array("I", map(self.SLEEPS.index, self._sleep)), environments,
                                          half_life, slowdown):
            raise ValueError("a team needs experts, and an environment to act in")

    @property
    def usage(self) -> list[int]:
        """The live list of how many steps each expert has acted for."""
        if self._shown is None:
            count = len(self._calls)
            self._shown = [int(steps) for steps in self._cells[_FIXED + count:_FIXED + 2 * count]]
        return self._shown

    @usage.setter
    def usage(self, counts: list[int]) -> None:
        self._shown = counts

    @property
    def choices(self) -> int:
        """How many actions there are to choose from."""
        return self.experts[0].choices

    @property
    def fading(self) -> float:
        """What a step leaves of a trace."""
        return max(expert.fading for expert in self.experts)

    @property
    def errors(self) -> dict[str, float]:
        """The latest TD error of each critic of the router, by name."""
        return self.router.errors

    def acting(self, *, environment: int = 0) -> int | None:
        """Which expert acts now, or None between episodes."""
        position = _cpu_backend().acting_learner(self._cells, self._place(environment))
        return None if position == len(self._calls) else position

    def _place(self, environment: int) -> int:
        return range(len(self._seen))[environment]

    def select_action(self, inputs: NetworkFrames | None = None, *,
                      available_actions: Iterable[SupportsIndex] | None = None, environment: int = 0) -> ActionDecision:
        """Let the router choose an expert, and that one an action, as ActorCritic.select_action() does."""
        first = self._seen[environment] is None
        if first:
            if inputs is None:
                raise ValueError("inputs are required for the first action of an episode")
            self._seen[environment] = inputs
        elif inputs is not None:
            raise ValueError("the next observation was already reported")
        seen, before = self._seen[environment], self.acting(environment=environment)
        called = [position for position, wants in self._wake.items() if wants(seen)]  # type: ignore[arg-type]  # one is there
        position = self.router.select_action(seen if first else None, available_actions=called or None,
                                             environment=environment).action
        expert = self.experts[position]
        if before is not None and before != position:
            self.experts[before].rest(environment=environment)
        turn = _cpu_backend().take_turn(self._cells, self._place(environment), position)
        if turn["keep"] != 1.0:
            expert.keep_activity(turn["keep"], environment=environment)
        if self._shown is not None:
            self._shown[position] += 1
        return expert.select_action(seen if turn["waking"] else None, available_actions=available_actions,
                                    environment=environment)

    def report_reward(self, reward: float, next_inputs: NetworkFrames | None = None, *, terminated: bool = False,
                      truncated: bool = False, environment: int = 0, streams: Mapping[str, float] | None = None,
                      elapsed: float = 1.0) -> float:
        """Teach the expert that acted, the router, and through their traces the experts that sleep."""
        position = self.acting(environment=environment)
        if position is None:
            raise RuntimeError("select an action before reporting its reward")
        report: _Report = {"terminated": terminated, "truncated": truncated, "environment": environment, "elapsed": elapsed}
        delta = self.experts[position].report_reward(reward, next_inputs, streams=streams, **report)
        self.router.report_reward(reward - self._costs[position], next_inputs, streams=streams, **report)
        ended = terminated or truncated
        self._pass_by(self.experts[position].errors, next_inputs, elapsed, ended, environment)
        self._seen[environment] = None if ended else next_inputs
        return delta

    def _pass_by(self, errors: Mapping[str, float], seen: NetworkFrames | None, elapsed: float, ended: bool,
                 environment: int) -> None:
        """Let the experts that sleep learn from the errors and look at what is seen, where the library says so."""
        fading = array("d", [expert.fading for expert in self.experts])
        _cpu_backend().pass_turn_by(self._cells, self._place(environment), elapsed, ended, fading, self._calls)
        for expert, call in zip(self.experts, self._calls):
            if call & _LEARN:
                expert.learn_from({name: errors.get(name, 0.0) for name in expert.errors}, elapsed=elapsed, ended=ended,
                                  environment=environment)
            if call & _WATCH:
                expert.watch(seen, environment=environment)  # type: ignore[arg-type]  # asked only where the episode goes on

    def rest(self, *, environment: int = 0) -> None:
        """Leave an episode to another learner for now. The next select_action() then takes the observation."""
        position = self.acting(environment=environment)
        if position is not None:
            self.experts[position].rest(environment=environment)
        self.router.rest(environment=environment)
        _cpu_backend().leave_turn(self._cells, self._place(environment))
        self._seen[environment] = None

    def keep_activity(self, share: float, *, environment: int = 0) -> None:
        """Let only a share of the activity of the router and its experts last."""
        for learner in (self.router, *self.experts):
            learner.keep_activity(share, environment=environment)

    def learn_from(self, errors: float | Mapping[str, float], *, elapsed: float = 1.0, ended: bool = False,
                   environment: int = 0) -> None:
        """Let TD errors that another learner found teach what was done here before."""
        for learner in (self.router, *self.experts):
            learner.learn_from(errors, elapsed=elapsed, ended=ended, environment=environment)
        _cpu_backend().pass_turn_over(self._cells, self._place(environment), elapsed, ended)
        if ended:
            self._seen[environment] = None

    def watch(self, inputs: NetworkFrames, *, environment: int = 0) -> None:
        """Let the router and its experts see an observation without acting on it."""
        for learner in (self.router, *self.experts):
            learner.watch(inputs, environment=environment)

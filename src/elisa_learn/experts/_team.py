"""A team of learners that take turns."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Mapping
from ctypes import CFUNCTYPE, POINTER, Structure, byref, c_double, c_int32, c_uint32, c_uint64, py_object
from operator import index
from typing import TYPE_CHECKING, Any, Final, Literal, SupportsIndex, Union

from .._callers import Closed, ShownList, own_methods
from .._handles import Handle
from .._layers import _sequence_buffer
from .._library_calls import lend, quick, sizing, whole
from .._reward._actor_critic import ActionDecision, ActorCritic, refusal
from .._reward._critics import CriticSet, elapsed_time
from ..estimation._saved import settled

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .._types import FilePath, Floats, NetworkFrames

    Learner = Union[ActorCritic, "ExpertTeam"]
    Sleep = Literal["freeze", "reset", "decay", "slow"]

_KIND: Final = "owned_team"
# How many numbers come before how each expert sleeps, and what the library answers where nobody has acted, or it cannot go on.
_FIXED: Final = 4
_UNSTARTED: Final = 30
_REFUSED: Final = 5
# What a team asks of a learner that the library does not run by itself.
_TURNS: Final = ("select_action", "report_reward", "learn_from", "watch", "rest", "keep_activity")


class ExpertTeam(Closed):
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
        asleep = [sleep] * count if isinstance(sleep, str) else list(sleep)
        if len(asleep) != count or any(way not in self.SLEEPS for way in asleep):
            raise ValueError(f"sleep must be one of {', '.join(self.SLEEPS)}, or one for each expert")
        if not half_life > 0.0 or slowdown < 1:
            raise ValueError("half_life must be positive and slowdown at least one")
        if router.choices != count or len({expert.choices for expert in self.experts}) != 1:
            raise ValueError("the router must choose among the experts, and they among the same actions")
        prices = array("d", (price * cost for cost in (costs or [1.0] * count)))
        if len(prices) != count:
            raise ValueError("costs must have a number for each expert")
        self._wake = dict(wake or {})
        self._seen: list[NetworkFrames | None] = [None] * environments
        # Who acts in every environment and how long the others have slept, which the library follows.
        ways, number = array("I", map(self.SLEEPS.index, asleep)), array("Q", (0,))
        settled(quick(f"{_KIND}_open")(*lend(ways), *lend(prices), whole(environments), c_double(half_life), whole(slowdown),
                                       *lend(number)), "a team needs experts, and an environment to act in")
        self._hold(Handle.adopted(_KIND, number[0]))

    def _hold(self, team: Handle) -> None:
        """Keep the library's record, and a live view of its cells."""
        self._team, (self._cells,) = team, team.lent("d")

    def __getstate__(self) -> dict[str, Any]:
        state = {**self.__dict__, "_cells": array("d", self._cells.tobytes())}
        del state["_team"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._hold(Handle(_KIND, *lend(state["_cells"]), how="over"))

    @property
    def usage(self) -> list[int]:
        """How many steps each expert has acted for."""
        count = len(self.experts)
        return ShownList(map(int, self._cells[_FIXED + count:_FIXED + 2 * count]), "take the difference from an earlier list")

    def save(self, path: FilePath) -> None:
        """Write who acts and how long the others have slept to `path`, replacing the file only once it is complete.

        The experts and the router are saved by themselves.
        """
        self._team.save(path)

    def restore(self, path: FilePath) -> None:
        """Go on as `save` wrote it of a team of as many experts and environments. How they sleep, and what they cost, comes from it too.

        Where an episode was under way, give the next select_action() what was seen last.
        """
        team = Handle.load(_KIND, path)
        if team.lent("d")[0][:2] != self._cells[:2]:
            raise ValueError("the file is about another number of experts or environments")
        self._hold(team)
        self._seen = [None for _ in self._seen]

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
        position = sizing("teams_acting")(*lend(self._cells), whole(self._place(environment)))
        return None if position == len(self.experts) else position

    def _place(self, environment: SupportsIndex) -> int:
        return range(len(self._seen))[index(environment)]

    def select_action(self, inputs: NetworkFrames | None = None, *,
                      available_actions: Iterable[SupportsIndex] | None = None, environment: int = 0) -> ActionDecision:
        """Let the router choose an expert, and that one an action, as ActorCritic.select_action() does."""
        place = self._place(environment)
        if (self._seen[place] is None) == (inputs is None):
            raise ValueError("inputs are required for the first action of an episode" if inputs is None
                             else "the next observation was already reported")
        if inputs is not None:
            self._seen[place] = inputs
        members = self._members(place)
        if members is not None:
            return self._chosen(place, members, available_actions)
        call = _Call(self, environment, self._seen[place])
        call.available_actions = available_actions
        call.make("choose", place, (), lend(array("I", (0, 0))))
        return call.decision

    def report_reward(self, reward: float, next_inputs: NetworkFrames | None = None, *, terminated: bool = False,
                      truncated: bool = False, environment: int = 0, streams: Mapping[str, float] | None = None,
                      elapsed: float = 1.0) -> float:
        """Teach the expert that acted, the router, and through their traces the experts that sleep."""
        place, ended = self._place(environment), terminated or truncated
        members = self._members(place)
        if members is not None and (terminated or next_inputs is not None):
            ending = 1 if terminated else 2 if truncated else 0
            rewards = self.router._critics.rewards(reward, streams)
            return self._rewarded(place, members, rewards, next_inputs, elapsed_time(elapsed), ending)
        call = _Call(self, environment, next_inputs)
        call.reward, call.report = reward, {"streams": streams, "terminated": terminated, "truncated": truncated}
        delta = array("d", (0.0,))
        call.make("reward", place, (c_double(elapsed), c_uint32(ended)), lend(delta))
        self._seen[place] = None if ended else next_inputs
        return delta[0]

    def _members(self, place: int) -> array[int] | None:
        """The library's numbers for the experts and the router in a call that runs them, or None where it has to ask each.

        That is so where one is no plain ActorCritic on the CPU, where two share a network, and where their critics differ.
        """
        actors: list[Any] = [*self.experts, self.router]
        numbers = array("Q")
        for actor in actors:
            plain = type(actor) is ActorCritic and not own_methods(actor, ActorCritic, _TURNS)
            lent = actor._lent(place) if plain and place < len(actor._models) else None
            if lent is None or actor._critics.streams != actors[0]._critics.streams or actor._critics.names != actors[0]._critics.names or not set(lent).isdisjoint(numbers):
                return None
            numbers.extend(lent)
            actor._ran_elsewhere(place)
        return numbers

    def _shown(self, inputs: NetworkFrames | None) -> Floats:
        """An observation as all the learners read it."""
        if inputs is None:
            return array("f")
        frames = _sequence_buffer(inputs, 1, self.router._models[0]._layers[0].inputs, "inputs", borrow=True)
        if not len(frames):
            raise ValueError("inputs must contain at least one frame")
        return frames

    def _chosen(self, place: int, members: array[int], available_actions: Iterable[SupportsIndex] | None) -> ActionDecision:
        """What the library lets the team do where all of it lies there."""
        seen, found = self._seen[place], array("I", (0, 0))
        # Only an episode that has begun is asked about.
        called = array("I", (position for position, wants in self._wake.items() if seen is not None and wants(seen)))
        first = self.experts[0]
        assert isinstance(first, ActorCritic)  # as every member is that the library has
        status = quick("actor_teams_choose")(*lend(self._cells), whole(place), *lend(members), c_uint32(self.router._threads),
                                             *lend(self._shown(seen)), *lend(called),
                                             *lend(first._available(available_actions)), *lend(found))
        if status:
            raise refusal(status, "choose")
        actor = self.experts[found[0]]
        assert isinstance(actor, ActorCritic)
        return actor._decided(place)

    def _rewarded(self, place: int, members: array[int], rewards: array[float], seen: NetworkFrames | None, elapsed: float,
                  ending: int) -> float:
        # Every critic of the task's own reward pays for the expert that acted.
        streams, delta = self.router._critics.streams, array("d", (0.0,))
        charged = array("I", (critic for critic in range(1, len(streams)) if streams[critic] == CriticSet.OWN))
        status = quick("actor_teams_reward")(*lend(self._cells), whole(place), *lend(members), c_uint32(self.router._threads),
                                             *lend(self._shown(None if ending == 1 else seen)), *lend(rewards), *lend(charged),
                                             c_double(elapsed), c_uint32(ending), *lend(delta))
        if status:
            raise refusal(status, "reward")
        self._seen[place] = None if ending else seen
        return delta[0]

    def rest(self, *, environment: int = 0) -> None:
        """Leave an episode to another learner for now. The next select_action() then takes the observation."""
        place = self._place(environment)
        _Call(self, environment).make("rest", place)
        self._seen[place] = None

    def keep_activity(self, share: float, *, environment: int = 0) -> None:
        """Let only a share of the activity of the router and its experts last."""
        _Call(self, environment).make("keep", self._place(environment), (c_double(share),))

    def learn_from(self, errors: float | Mapping[str, float], *, elapsed: float = 1.0, ended: bool = False,
                   environment: int = 0) -> None:
        """Let TD errors that another learner found teach what was done here before."""
        call, place = _Call(self, environment), self._place(environment)
        call.errors = errors
        call.make("learn", place, (c_double(elapsed), c_uint32(ended)))
        if ended:
            self._seen[place] = None

    def watch(self, inputs: NetworkFrames, *, environment: int = 0) -> None:
        """Let the router and its experts see an observation without acting on it."""
        _Call(self, environment, inputs).make("watch", self._place(environment))


class _Call:
    """One call of a team, with what its learners need to do what the library asks. What one of them raises ends it."""

    decision: ActionDecision
    reward: float
    report: dict[str, Any]
    errors: float | Mapping[str, float]
    available_actions: Iterable[SupportsIndex] | None

    def __init__(self, team: ExpertTeam, environment: int, seen: NetworkFrames | None = None) -> None:
        self.learners: list[Learner] = [*team.experts, team.router]
        self.cells, self.wake, self.environment, self.seen = team._cells, team._wake, environment, seen
        self.error: BaseException | None = None

    def make(self, name: str, place: int, settings: tuple[Any, ...] = (), found: tuple[Any, ...] = ()) -> None:
        """Call the library's function for the environment at a place."""
        learners = _Learners.from_buffer_copy(_ASKED)
        learners.context, learners.alarms = py_object(self), bool(self.wake)
        status = quick(f"teams_{name}")(*lend(self.cells), whole(place), *settings, byref(learners), *found)
        if self.error is not None:
            raise self.error
        if status == _UNSTARTED:
            raise RuntimeError("select an action before reporting its reward")
        settled(status, "the router chose an expert that the team does not have" if status == _REFUSED else None)

    def choose(self, learner: int, _: int, menu: Any, count: int, fresh: int, action: Any) -> None:  # noqa: ANN401 - pointers
        router = learner == len(self.learners) - 1
        choice = self.learners[learner].select_action(
            self.seen if fresh else None, available_actions=(menu[:count] if count else None) if router else self.available_actions,
            environment=self.environment)
        action[0] = choice.action
        if not router:
            self.decision = choice

    def teach(self, learner: int, _: int, cost: float, elapsed: float, __: int, error: Any) -> None:  # noqa: ANN401 - a pointer
        delta = self.learners[learner].report_reward(self.reward - cost, self.seen, elapsed=elapsed, environment=self.environment,
                                                     **self.report)
        if learner < len(self.learners) - 1:
            error[0] = delta

    def learn(self, learner: int, teacher: int, _: int, elapsed: float, ended: int) -> None:
        own, errors = self.learners[learner], getattr(self, "errors", None)
        if errors is None:
            found = self.learners[teacher].errors
            errors = {name: found.get(name, 0.0) for name in own.errors}
        own.learn_from(errors, elapsed=elapsed, ended=bool(ended), environment=self.environment)

    def watch(self, learner: int, _: int) -> None:
        self.learners[learner].watch(self.seen, environment=self.environment)  # type: ignore[arg-type]  # one is there

    def rest(self, learner: int, _: int) -> None:
        self.learners[learner].rest(environment=self.environment)

    def keep(self, learner: int, _: int, share: float) -> None:
        self.learners[learner].keep_activity(share, environment=self.environment)

    def fading(self, learner: int) -> float:
        return self.learners[learner].fading

    def wanted(self, learner: int, _: int) -> bool:
        return learner in self.wake and bool(self.wake[learner](self.seen))  # type: ignore[arg-type]  # one is there


def _answering(work: Callable[..., float | None]) -> Callable[..., float]:
    """A callback of the library's that answers what a method of the call does, 0 for nothing, and -1 where it raises."""
    def answered(call: _Call, *arguments: Any) -> float:  # noqa: ANN401 - numbers and pointers
        try:
            return work(call, *arguments) or 0
        except BaseException as error:  # noqa: BLE001 - raised again once the library has answered
            call.error = error
            return -1

    return answered


def _asked(answer: type, *arguments: type) -> Any:  # noqa: ANN401 - the type of a function
    return CFUNCTYPE(answer, py_object, *arguments)


class _Learners(Structure):
    """`ElisaLearnLearners`."""

    _fields_ = [("context", py_object),
                ("choose", _asked(c_int32, c_uint64, c_uint64, POINTER(c_uint32), c_uint64, c_uint32, POINTER(c_uint32))),
                ("reward", _asked(c_int32, c_uint64, c_uint64, c_double, c_double, c_uint32, POINTER(c_double))),
                ("learn", _asked(c_int32, c_uint64, c_uint64, c_uint64, c_double, c_uint32)),
                *((name, _asked(c_int32, c_uint64, c_uint64)) for name in ("watch", "rest")),
                ("keep", _asked(c_int32, c_uint64, c_uint64, c_double)), ("fading", _asked(c_double, c_uint64)),
                ("wanted", _asked(c_int32, c_uint64, c_uint64)), ("alarms", c_uint32), ("reserved", c_uint32)]


# What every call copies, as that is much faster than to fill one in.
_ASKED: Final = _Learners(None, *(kind(_answering(work)) for (_, kind), work in zip(_Learners._fields_[1:9], (  # type: ignore[misc]
    _Call.choose, _Call.teach, _Call.learn, _Call.watch, _Call.rest, _Call.keep, _Call.fading, _Call.wanted))))

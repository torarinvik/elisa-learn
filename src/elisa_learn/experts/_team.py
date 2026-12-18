"""A team of learners that take turns."""

from __future__ import annotations

from collections.abc import Callable, Mapping


class _Member:
    """What a team remembers of one expert in one environment."""

    def __init__(self):
        # How long it has slept, and how many steps ago it last looked; None where it never ran in this episode.
        self.slept, self.unseen = None, 0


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

    SLEEPS = ("freeze", "reset", "decay", "slow")
    # Traces weaker than this no longer teach.
    _FAINT = 1e-4

    def __init__(self, experts, router, *, sleep="freeze", half_life=10.0, slowdown=4, price=0.0, costs=None,
                 wake: Mapping[int, Callable] | None = None, environments=1):
        self.experts, self.router = list(experts), router
        count = len(self.experts)
        self._sleep = [sleep] * count if isinstance(sleep, str) else list(sleep)
        if len(self._sleep) != count or any(way not in self.SLEEPS for way in self._sleep):
            raise ValueError(f"sleep must be one of {', '.join(self.SLEEPS)}, or one for each expert")
        if not half_life > 0.0 or slowdown < 1:
            raise ValueError("half_life must be positive and slowdown at least one")
        if router.choices != count or len({expert.choices for expert in self.experts}) != 1:
            raise ValueError("the router must choose among the experts, and they among the same actions")
        self._half_life, self._slowdown = half_life, slowdown
        self._costs = [price * cost for cost in (costs or [1.0] * count)]
        if len(self._costs) != count:
            raise ValueError("costs must have a number for each expert")
        self._wake = dict(wake or {})
        self._members = [[_Member() for _ in self.experts] for _ in range(environments)]
        self._acting = [None] * environments
        self._seen = [None] * environments
        self.usage = [0] * count

    @property
    def choices(self):
        """How many actions there are to choose from."""
        return self.experts[0].choices

    @property
    def fading(self):
        """What a step leaves of a trace."""
        return max(expert.fading for expert in self.experts)

    @property
    def errors(self):
        """The latest TD error of each critic of the router, by name."""
        return self.router.errors

    def acting(self, *, environment=0):
        """Which expert acts now, or None between episodes."""
        return self._acting[environment]

    def select_action(self, inputs=None, *, available_actions=None, environment=0):
        """Let the router choose an expert, and that one an action, as ActorCritic.select_action() does."""
        first = self._seen[environment] is None
        if first:
            if inputs is None:
                raise ValueError("inputs are required for the first action of an episode")
            self._seen[environment] = inputs
        elif inputs is not None:
            raise ValueError("the next observation was already reported")
        seen, before = self._seen[environment], self._acting[environment]
        called = [position for position, wants in self._wake.items() if wants(seen)]
        position = self.router.select_action(seen if first else None, available_actions=called or None,
                                             environment=environment).action
        expert, member = self.experts[position], self._members[environment][position]
        if before is not None and before != position:
            self.experts[before].rest(environment=environment)
            self._members[environment][before].slept = 0.0
        unseen = None if position == before else self._woken(position, expert, member, seen, environment)
        self._acting[environment] = position
        self.usage[position] += 1
        return expert.select_action(unseen, available_actions=available_actions, environment=environment)

    def _woken(self, position, expert, member, seen, environment):
        """Wake an expert, and return what it has yet to see."""
        if member.slept is not None:
            if self._sleep[position] == "reset":
                expert.keep_activity(0.0, environment=environment)
            elif self._sleep[position] == "decay":
                expert.keep_activity(0.5 ** (member.slept / self._half_life), environment=environment)
        member.slept, member.unseen = None, 0
        return seen

    def report_reward(self, reward, next_inputs=None, *, terminated=False, truncated=False, environment=0,
                      streams=None, elapsed=1.0):
        """Teach the expert that acted, the router, and through their traces the experts that sleep."""
        position = self._acting[environment]
        if position is None:
            raise RuntimeError("select an action before reporting its reward")
        report = dict(terminated=terminated, truncated=truncated, environment=environment, elapsed=elapsed)
        delta = self.experts[position].report_reward(reward, next_inputs, streams=streams, **report)
        self.router.report_reward(reward - self._costs[position], next_inputs, streams=streams, **report)
        ended = terminated or truncated
        errors = self.experts[position].errors
        for other, member in enumerate(self._members[environment]):
            if other != position and member.slept is not None:
                self._sleep_on(other, member, errors, next_inputs, elapsed, ended, environment)
        if ended:
            self._members[environment] = [_Member() for _ in self.experts]
            self._acting[environment] = None
        self._seen[environment] = None if ended else next_inputs
        return delta

    def _sleep_on(self, position, member, errors, seen, elapsed, ended, environment):
        expert = self.experts[position]
        member.slept += elapsed
        if ended or expert.fading ** member.slept > self._FAINT:
            shared = {name: errors.get(name, 0.0) for name in expert.errors}
            expert.learn_from(shared, elapsed=elapsed, ended=ended, environment=environment)
        if self._sleep[position] == "slow" and not ended:
            member.unseen += 1
            if member.unseen == self._slowdown:
                member.unseen = 0
                expert.watch(seen, environment=environment)

    def rest(self, *, environment=0):
        """Leave an episode to another learner for now. The next select_action() then takes the observation."""
        position = self._acting[environment]
        if position is not None:
            self.experts[position].rest(environment=environment)
            self._members[environment][position].slept = 0.0
        self.router.rest(environment=environment)
        self._acting[environment] = self._seen[environment] = None

    def keep_activity(self, share, *, environment=0):
        """Let only a share of the activity of the router and its experts last."""
        for learner in (self.router, *self.experts):
            learner.keep_activity(share, environment=environment)

    def learn_from(self, errors, *, elapsed=1.0, ended=False, environment=0):
        """Let TD errors that another learner found teach what was done here before."""
        for learner in (self.router, *self.experts):
            learner.learn_from(errors, elapsed=elapsed, ended=ended, environment=environment)
        for member in self._members[environment]:
            member.slept = None if member.slept is None else member.slept + elapsed
        if ended:
            self._members[environment] = [_Member() for _ in self.experts]
            self._acting[environment] = self._seen[environment] = None

    def watch(self, inputs, *, environment=0):
        """Let the router and its experts see an observation without acting on it."""
        for learner in (self.router, *self.experts):
            learner.watch(inputs, environment=environment)

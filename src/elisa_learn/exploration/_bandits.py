"""Choosing among a few options by how they have turned out."""

from __future__ import annotations

from array import array
from functools import partial
from math import inf
from random import Random
from threading import Lock
from typing import TYPE_CHECKING, Any, Final, Generic, TypeVar, Union

from .._callers import Closed, refuse_own
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence

    from typing_extensions import Buffer, Self

    from .._types import Values


# Where the random words are among a bandit's cells, and where what each option brought begins.
_WORDS: Final = 11
_FIRST: Final = 640
_NOTHING: Final = array("d")
_EVERY: Final = array("I")

if TYPE_CHECKING:
    # The numbers that a choice depends on, None where it depends on none.
    Context = Union[Iterable[float], None]
    # Which options may be chosen at each step, one flag for each.
    Flags = Union[Sequence[int], Buffer]

Name = TypeVar("Name", bound="Hashable")
Settings = TypeVar("Settings")


class Bandit(Closed):
    """Chooses one of `arms` options again and again, and learns from what each brought.

    discount below one forgets old results, for options that change. With
    cost_limit, only options whose cost may well be within it are chosen, or
    the cheapest where none may.

    Everything the bandit knows, the state of its random numbers included, is
    in one array of doubles that the native library works on.
    """
    arms: int

    # How the library scores the options: not at all, or as the classes below say.
    _KIND = 0

    def __init__(self, arms: int, *, discount: float = 1.0, cost_limit: float | None = None, seed: int = 0) -> None:
        self._begin(arms, 0, discount, cost_limit, seed)

    def __init_subclass__(cls, **options: object) -> None:
        super().__init_subclass__(**options)
        own = sorted(vars(cls).keys() & {"_score", "_affordable", "_noise"})
        if own:
            raise TypeError(f"the library would not call {cls.__name__}'s own {', '.join(own)}: override choose(), or handle Bandits::Ranking in Elisa")

    def _begin(self, arms: int, features: int, discount: float, cost_limit: float | None, seed: int,
               confidence: float = 0.0, noise: float = 0.0, prior: float = 0.0, drift: float = 0.0) -> None:
        if arms < 1 or not 0.0 < discount <= 1.0:
            raise ValueError("a bandit needs arms, and a discount in (0, 1]")
        self.arms, self._features = int(arms), int(features)
        self._cells = array("d", bytes(8 * (_FIRST + self.arms * (4 + features + features * features) + 3 * features + 3)))
        # The list of counts, once a caller has obtained a mutable reference.
        self._shown: list[float] | None = None
        plain = type(seed) is int and 0 <= seed < 2**64
        if not _cpu_backend().bandit_begin(self._cells, self._KIND, self.arms, self._features, discount,
                                           inf if cost_limit is None else cost_limit, confidence, noise, prior, drift,
                                           seed if plain else 0):
            raise ValueError("a bandit cannot have these settings")
        if not plain:
            words = Random(seed).getstate()[1]
            self._cells[_WORDS:_WORDS + 624] = array("d", words[:-1])

    def choose(self, context: Context | None = None, *, available: Iterable[int] | None = None) -> int:
        """The option to take now, among the available ones."""
        shown = self._shown
        if shown is not None:
            self._take_counts(shown)
        if available is None and not self._features:
            arm = _cpu_backend().bandit_choose_any(self._cells)
        else:
            allowed = _EVERY if available is None else array("I", available)
            if available is not None and not allowed:
                raise ValueError("there must be an option to choose")
            arm = _cpu_backend().bandit_choose(self._cells, self._row(context), allowed)
        if arm < 0:
            if not self._KIND:
                raise NotImplementedError("a Bandit has no rule to choose by: take UCB or ThompsonSampling, or override choose()")
            raise ValueError("the options must exist, and their results be finite")
        return arm

    def learn(self, arm: int, reward: float, *, cost: float = 0.0, context: Context | None = None) -> None:
        """Take in what an option brought."""
        shown = self._shown
        if shown is not None:
            self._take_counts(shown)
        learned = (_cpu_backend().bandit_learn(self._cells, arm, reward, cost, self._row(context)) if self._features
                   else _cpu_backend().bandit_learn_plain(self._cells, arm, reward, cost))
        if not learned:
            raise IndexError("there is no such option")
        if shown is not None:
            shown[:] = self._part(0)

    def _row(self, context: Context) -> array[float]:
        """What the library takes for a context, which the bandits without features ignore."""
        return _NOTHING

    def _part(self, number: int) -> memoryview[float]:
        """One number for each option: how often it was tried, then the sums of its results, of their squares and of its costs."""
        first, last = _FIRST + number * self.arms, _FIRST + (number + 1) * self.arms
        return memoryview(self._cells)[first:last]  # type: ignore[return-value]  # its cells are FP64

    @property
    def counts(self) -> list[float]:
        """The live list of counts, including discounted observations."""
        if self._shown is None:
            self._shown = list(self._part(0))
        return self._shown

    @counts.setter
    def counts(self, values: list[float]) -> None:
        self._shown = values

    def _take_counts(self, shown: list[float]) -> None:
        """Take over what a caller may have changed in the list of counts."""
        if len(shown) != self.arms:
            raise ValueError("expected one count per arm")
        self._part(0)[:] = array("d", shown)

    def _play(self, rewards: Values, costs: Values, available: Flags, draws: Values, extra: Values,
              choices: Buffer) -> None:
        shown = self._shown
        if shown is not None:
            self._take_counts(shown)
        played = _cpu_backend().bandit_play(self._cells, rewards, costs, available, draws, extra, choices)
        if shown is not None:
            shown[:] = self._part(0)
        if not played:
            raise ValueError("check bandit batch dimensions, finite inputs, available arms and draws in [0, 1)")

    def _prepare(self, rewards: Buffer, draws: Buffer, choices: Buffer, costs: Buffer | None, available: Buffer,
                 extra: Buffer) -> Callable[[], None]:
        output = memoryview(choices)
        if output.readonly or not output.c_contiguous or output.format != "I":
            raise ValueError("provide writable contiguous unsigned integer choices")
        return partial(self._play, memoryview(rewards), memoryview(_NOTHING if costs is None else costs),
                       memoryview(available), memoryview(draws), memoryview(extra), output)

    def decision_context(self, context: Context) -> Context:
        """Keep the context for delayed feedback. Override for mutable inputs."""
        return context

    def cells(self) -> array[float]:
        """A copy of everything the bandit knows, as the native library works on it."""
        if self._shown is not None:
            self._take_counts(self._shown)
        return self._cells[:]

    def mean(self, arm: int) -> float:
        """What an option has brought on average, or zero before its first try."""
        count = self._cells[_FIRST + range(self.arms)[arm]] if self._shown is None else self._shown[arm]
        return self._part(1)[arm] / count if count else 0.0

    def best(self) -> int:
        """The option that has brought the most on average."""
        if self._shown is not None:
            self._take_counts(self._shown)
        refuse_own(self, Bandit, ("mean",), "override best() too")
        return _cpu_backend().bandit_best(self._cells)


class UCB(Bandit):
    """Takes each option for as good as it may well be: its average, and more the less it was tried."""

    _KIND = 1

    def __init__(self, arms: int, *, confidence: float = 2.0, discount: float = 1.0, cost_limit: float | None = None,
                 seed: int = 0) -> None:
        self._begin(arms, 0, discount, cost_limit, seed, confidence)

    def run_into(self, rewards: Values, draws: Values, choices: Buffer, *, costs: Values = (),
                 available: Flags = b"") -> None:
        """Play rows of rewards in Elisa with a uniform tie draw per step."""
        self._play(rewards, costs, available, draws, _NOTHING, choices)

    def prepare_batch(self, rewards: Buffer, draws: Buffer, choices: Buffer, *, costs: Buffer | None = None,
                      available: Buffer = b"") -> Callable[[], None]:
        """Bind reusable trial buffers. Fill them in place before each call."""
        return self._prepare(rewards, draws, choices, costs, available, _NOTHING)


class ThompsonSampling(Bandit):
    """Draws how good each option is from what is known of it, and takes the best draw."""

    _KIND = 2

    def run_into(self, rewards: Values, draws: Values, choices: Buffer, *, samples: Values, costs: Values = (),
                 available: Flags = b"") -> None:
        """Play rows in Elisa with independent standard normal samples per arm and step."""
        self._play(rewards, costs, available, draws, samples, choices)

    def prepare_batch(self, rewards: Buffer, draws: Buffer, choices: Buffer, *, samples: Buffer,
                      costs: Buffer | None = None, available: Buffer = b"") -> Callable[[], None]:
        """Bind reusable trial buffers. Fill them in place before each call."""
        return self._prepare(rewards, draws, choices, costs, available, samples)


class LinearBandit(Bandit):
    """Chooses by context: each option's results are expected to follow `features` numbers in a straight line.

    confidence is how many standard deviations of doubt count for an option.
    Where options change, doubt about them grows by `drift` at each result.
    """

    _KIND = 3

    def __init__(self, arms: int, features: int, *, confidence: float = 1.0, noise: float = 1.0, prior: float = 1.0,
                 drift: float = 0.0, discount: float = 1.0, cost_limit: float | None = None, seed: int = 0) -> None:
        self._begin(arms, features, discount, cost_limit, seed, confidence, noise, prior, drift)

    def decision_context(self, context: Context) -> array[float]:
        return array("d", context)  # type: ignore[arg-type]  # without a context this raises TypeError

    def run_into(self, rewards: Values, draws: Values, choices: Buffer, *, contexts: Values, costs: Values = (),
                 available: Flags = b"") -> None:
        """Choose and update one model per step using a flat row of features per step."""
        self._play(rewards, costs, available, draws, contexts, choices)

    def prepare_batch(self, rewards: Buffer, draws: Buffer, choices: Buffer, *, contexts: Buffer,
                      costs: Buffer | None = None, available: Buffer = b"") -> Callable[[], None]:
        """Bind reusable trials and one context row per step."""
        return self._prepare(rewards, draws, choices, costs, available, contexts)

    def _row(self, context: Context) -> array[float]:
        if type(context) is array and context.typecode == "d":
            row = context
        else:
            row = array("d", context)  # type: ignore[arg-type]  # without a context this raises TypeError
        if len(row) != self._features:
            raise ValueError("a context has as many numbers as the bandit has features")
        return row

    def _line(self, arm: int) -> tuple[memoryview[float], memoryview[float]]:
        """The mean and the covariance of what is believed of an option's slopes."""
        size = self._features * (self._features + 1)
        line = memoryview(self._cells)[_FIRST + 4 * self.arms + arm * size:][:size]
        return line[:self._features], line[self._features:]  # type: ignore[return-value]  # its cells are FP64


class Decision(Generic[Name, Settings]):
    """A tuner's option and the policy that should receive its feedback."""

    __slots__ = ("name", "settings", "_policy", "_arm", "_context", "_lock")
    name: Name
    settings: Settings

    def __init__(self, name: Name, settings: Settings, policy: Bandit, arm: int, context: Context) -> None:
        self.name, self.settings = name, settings
        self._policy: Bandit | None = policy
        self._arm, self._context = arm, context
        self._lock = Lock()

    def __copy__(self) -> Self:
        return self

    def __getstate__(self) -> tuple[None, dict[str, Any]]:
        # Preserve the original slot layout for checkpoints without a lock.
        with self._lock:
            return None, {key: getattr(self, key) for key in Decision.__slots__ if key != "_lock"}

    def __setstate__(self, state: tuple[None, dict[str, Any]]) -> None:
        _, fields = state
        for key, value in fields.items():
            setattr(self, key, value)
        self._lock = Lock()

    def report(self, score: float, *, cost: float = 0.0) -> None:
        """Credit this choice once, even if a different policy is now active."""
        with self._lock:
            policy = self._policy
            if policy is None:
                raise RuntimeError("this decision has already received feedback")
            self._policy = None
        # Custom policies may call back into the tuner. Never hold the lock across learn().
        policy.learn(self._arm, score, cost=cost, context=self._context)


class Tuner(Generic[Name, Settings]):
    """Finds settings that work, such as learning rates, optimizers or time constants.

    options names each choice and holds its settings. choose() picks one, and
    report() says how well it did, by a score that does not depend on the
    settings themselves.
    """

    def __init__(self, options: Mapping[Name, Settings], bandit: Bandit | None = None) -> None:
        self.options: dict[Name, Settings] = dict(options)
        self._names = tuple(self.options)
        self.bandit: ThompsonSampling | Bandit = ThompsonSampling(len(self._names)) if bandit is None else bandit
        if self.bandit.arms != len(self._names):
            raise ValueError("the bandit must have an arm for each option")
        self._chosen: Decision[Name, Settings] | None = None

    def decide(self, context: Context | None = None) -> Decision[Name, Settings]:
        """Choose independently of the latest choose/report pair."""
        policy = self.bandit
        if policy.arms != len(self._names):
            raise ValueError("the bandit must have an arm for each option")
        context = policy.decision_context(context)
        arm = policy.choose(context)
        name = self._names[arm]
        return Decision(name, self.options[name], policy, arm, context)

    def choose(self, context: Context | None = None) -> tuple[Name, Settings]:
        """The name and settings to use now."""
        self._chosen = self.decide(context)
        return self._chosen.name, self._chosen.settings

    def report(self, score: float, *, cost: float = 0.0) -> None:
        """Say how well the latest choice did."""
        if self._chosen is None:
            raise RuntimeError("choose() before reporting a score")
        decision, self._chosen = self._chosen, None
        decision.report(score, cost=cost)

    @property
    def best(self) -> Name:
        """The name of the option that has done best on average."""
        return self._names[self.bandit.best()]

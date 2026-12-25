"""Estimators of hidden states, behind one interface."""

from __future__ import annotations

from array import array
from ctypes import CFUNCTYPE, POINTER, Structure, byref, c_double, c_int32, c_uint64, c_void_p
from functools import partial
from itertools import chain, count, islice
from math import nan
from operator import index
from struct import iter_unpack
from typing import TYPE_CHECKING, Any, Final, NamedTuple, SupportsIndex, TypeVar, Union

from .._callers import Closed, Uncopied, refuse_own
from .._handles import Handle, done
from .._library_calls import lend, lend_as, measuring, quick, real, sizing, whole
from .._listener import Listener
from ._pooling import pooled

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence

    from .._types import FilePath, Floats

    Matrix = Sequence[Sequence[float]]
    # A covariance, or the variances along one.
    Covariance = Union[Iterable[float], Iterable[Iterable[float]]]
    Guess = tuple[float, ...]
    Moved = Union[tuple[Iterable[float], Matrix], tuple[Iterable[float], Matrix, Covariance]]
    Kept = TypeVar("Kept")

_NOTHING = array("d")
_SHAPE, _IMPOSSIBLE = 1, 43


class Belief(NamedTuple):
    """What an estimator believes.

    mean and variance are its best guess of each number of the state and how
    unsure that is. probabilities holds one for each situation where there are
    a few of those instead, and covariance how the numbers' errors go together
    where that is known.
    """

    mean: tuple[float, ...] = ()
    variance: tuple[float, ...] = ()
    probabilities: tuple[float, ...] = ()
    covariance: tuple[tuple[float, ...], ...] = ()


class Estimator:
    """Follows something that cannot be seen outright.

    predict() moves the belief on, after `action` and over `dt`. correct()
    takes in an observation, or None where there was none, and returns its log
    likelihood. Predicting without correcting leaves the belief less sure.
    """

    def predict(self, action: Any = None, dt: float = 1.0) -> None:  # noqa: ANN401 - each kind of estimator has its own
        raise NotImplementedError

    def correct(self, observation: Any) -> float:  # noqa: ANN401 - each kind of estimator has its own
        raise NotImplementedError

    def belief(self) -> Belief:
        raise NotImplementedError


def _matrix(rows: Iterable[Iterable[float]], name: str, height: int | None = None,
            width: int | None = None) -> array[float]:
    rows = [tuple(map(float, row)) for row in rows]
    found = len(rows[0]) if rows else 0
    if not found or any(len(row) != found for row in rows) or (height or len(rows)) != len(rows) or (
            width or found) != found:
        raise ValueError(f"{name} has the wrong shape")
    return array("d", (value for row in rows for value in row))


def _diagonal(values: Covariance) -> Iterable[Iterable[float]]:
    """A square matrix from its rows, or from the numbers along its diagonal."""
    rows: list[Any] = list(values)
    if rows and not hasattr(rows[0], "__iter__"):
        rows = [[float(value) if row == column else 0.0 for column in range(len(rows))] for row, value in enumerate(rows)]
    return rows


class CategoricalFilter(Uncopied, Closed, Estimator):
    """Which of a few situations one is in, by Bayes' rule.

    transition[i][j] is the probability of going from situation i to j, or a
    mapping from each action to such a matrix. chances[i][o] is the
    probability of observing o in situation i, or a mapping from actions too,
    where what is seen depends on the action just taken.
    """

    _own_copy = "copy.deepcopy"

    def __init__(self, transition: Matrix | dict[Any, Matrix], chances: Matrix | dict[Any, Matrix],
                 prior: Iterable[float] | None = None) -> None:
        transitions = transition if isinstance(transition, dict) else {None: transition}
        given = chances if isinstance(chances, dict) else {None: chances}
        size = len(next(iter(given.values())))
        self._prior = array("d", [1.0 / size] * size if prior is None else prior)
        if len(self._prior) != size:
            raise ValueError("prior must give every situation a probability")
        tables = [_matrix(rows, "chances", size) for rows in given.values()]
        self._moves = dict(zip(transitions, count()))
        # An action whose table is missing gets one without outcomes, as long as nothing was seen after it.
        self._sights = dict(zip([*given, None] if None not in given else given, count()))
        # Every matrix and table one after another as the library reads them, and how many outcomes each table has.
        self._transitions = array("d", chain.from_iterable(_matrix(rows, "transition", size, size) for rows in transitions.values()))
        self._chances = array("d", chain.from_iterable(tables))
        self._outcomes = array("Q", [len(table) // size for table in tables] + [0] * (len(self._sights) - len(tables)))
        try:
            self._belief = Handle("followed_situation", *lend(self._prior), whole(self._sights[None]))
        except ValueError as error:
            raise ValueError("prior must give every situation a probability") from error

    def reset(self) -> None:
        """Believe again what was believed before anything was done or seen."""
        self._belief.does("restart", *lend(self._prior), whole(self._sights[None]))

    def _model(self) -> tuple[Any, ...]:
        return *lend(self._transitions), *lend(self._chances), *lend(self._outcomes)

    def _now(self, belief: Handle | None = None) -> tuple[array[float], int]:
        """How likely each situation is, and the place of the table that says what can be seen."""
        belief = belief or self._belief
        shares, table = array("d", bytes(8 * sizing("followed_situation_count")(belief.number))), array("Q", (0,))
        belief.does("belief", *lend(shares), *lend(table))
        return shares, table[0]

    def predict(self, action: Hashable = None, dt: float = 1.0) -> None:
        steps = int(dt)
        if dt != steps or dt < 0:
            raise ValueError("situations change in whole steps")
        self._belief.does("advance", *self._model(), whole(_of(self._moves, action)), whole(_of(self._sights, action)), whole(steps),
                          refusal="transition must lead from every situation to one of them")

    def correct(self, observation: SupportsIndex | None) -> float:
        if observation is None:
            return 0.0
        refuse_own(self, CategoricalFilter, ("weigh",), "say in chances what each situation makes likely, or override correct() too")
        place, score = index(observation), array("d", (0.0,))
        if place < 0:
            place += self._outcomes[self._now()[1]]
        status = quick("followed_situation_observe")(self._belief.number, *self._model(), whole(place), *lend(score))
        if status == _SHAPE:
            raise IndexError(f"there is no observation {observation} after this action")
        done(status, refusal="no situation allows this observation")
        return score[0]

    def weigh(self, likelihoods: Iterable[float]) -> float:
        """Take in how likely each situation made what was seen, and return the log likelihood of it."""
        score = array("d", (0.0,))
        self._belief.does("weigh", *lend(array("d", likelihoods)), *lend(score), refusal="no situation allows this observation")
        return score[0]

    def belief(self) -> Belief:
        return Belief(probabilities=tuple(self._now()[0]))

    def save(self, path: FilePath) -> None:
        """Write what is believed now to `path`, replacing the file only once it is complete."""
        self._belief.save(path)

    def restore(self, path: FilePath) -> None:
        """Go on from what `save` wrote, with the same tables in the same order as the filter that wrote it."""
        saved = Handle.load("followed_situation", path)
        shares, table = self._now(saved)
        if len(shares) != len(self._prior) or table >= len(self._sights):
            raise ValueError(f"the file is about {len(shares)} situations or other tables than this filter's")
        self._belief = saved

    def entropy(self) -> float:
        """How undecided the belief is, in nats."""
        return measuring("followed_situation_undecided")(self._belief.number)

    def smooth(self, observations: Iterable[SupportsIndex | None],
               actions: Iterable[Hashable] | None = None) -> list[tuple[float, ...]]:
        """The probabilities of each step's situation given every observation, before and after it."""
        observations = list(observations)
        actions = [None] * len(observations) if actions is None else list(actions)
        if len(actions) != len(observations):
            raise ValueError("provide one action per observation")
        self._start_smoothing()
        if not observations:
            return []
        places = {action: (_of(self._moves, action), _of(self._sights, action)) for action in set(actions)}
        moves, sights = map(partial(array, "I"), zip(*map(places.__getitem__, actions)))
        codes = [range(1, 1 + outcomes) for outcomes in self._outcomes]
        seen = array("I", [0 if own is None else codes[sight][own] for own, sight in zip(observations, sights)])
        rows = array("d", bytes(8 * len(seen) * len(self._prior)))
        self._belief.does("smooth", *self._model(), *lend(moves), *lend(sights), *lend(seen), *lend(rows),
                          refusal="no situation allows this observation")
        return list(iter_unpack(f"{len(self._prior)}d", rows))

    def _start_smoothing(self) -> None:
        refuse_own(self, CategoricalFilter, ("reset", "predict", "correct", "weigh"),
                   "smoothing takes the tables that the filter was made with, so say it there, or override smooth() too")
        self.reset()

    def smooth_into(self, codes: array[int] | memoryview[int], rows: Floats, *, action: Hashable = None) -> None:
        """Smooth a fixed-action sequence into a flat float64 output buffer.

        Supply contiguous uint32 codes, zero for missing and one plus the
        observation index otherwise. Each output row holds one probability
        per state. The filter restarts from its prior on each call.
        """
        steps, seen, output = len(codes), lend_as("I", codes, "codes"), lend_as("d", rows, "rows")
        if len(rows) != steps * len(self._prior):
            raise ValueError("provide one probability per state and step")
        self._start_smoothing()
        if steps:
            moves, sights = (array("I", (_of(places, action),)) * steps for places in (self._moves, self._sights))
            self._belief.does("smooth", *self._model(), *lend(moves), *lend(sights), *seen, *output,
                              refusal="invalid observation code or impossible observation")


def _of(matrices: dict[Any, Kept], action: Hashable) -> Kept:
    return matrices[action] if action in matrices else matrices[None]


class ExtendedKalmanFilter(Uncopied, Closed, Estimator):
    """A state that moves and is seen by functions that are nearly straight.

    move(mean, action, dt) returns where the state goes and the matrix of how
    each number of that changes with each number of the state, and may return
    the noise of the move as a third; see(mean) returns the same two for what
    is observed. noise and observation_noise are covariances, or the
    variances along one. A number of an observation that is None or not a
    number is missing.
    """

    _own_copy = "copy.deepcopy"

    def __init__(self, move: Callable[[tuple[float, ...], Any, float], Moved],
                 see: Callable[[tuple[float, ...]], tuple[Sequence[float], Matrix]], *, mean: Iterable[float],
                 covariance: Covariance, noise: Covariance, observation_noise: Covariance) -> None:
        self._move, self._see = move, see
        start = array("d", map(float, mean))
        size = self._size = len(start)
        self._noise = _matrix(_diagonal(noise), "noise", size, size)
        self._observation_noise = _matrix(_diagonal(observation_noise), "observation_noise")
        spread = _matrix(_diagonal(covariance), "covariance", size, size)
        try:
            # The library keeps what it believed at every step.
            self._state = Handle("followed_state", *lend(start), *lend(spread))
        except ValueError as error:
            raise ValueError("mean and covariance must be those of a state") from error

    def reset(self) -> None:
        self._state.does("restart")

    def _now(self) -> tuple[array[float], array[float]]:
        """The mean and the covariance, one row after another."""
        mean, covariance = array("d", bytes(8 * self._size)), array("d", bytes(8 * self._size**2))
        self._state.does("belief", *lend(mean), *lend(covariance))
        return mean, covariance

    def _sizes(self, state: Handle) -> array[int]:
        """How many numbers the state has, and how many steps there have been since reset()."""
        sizes = array("Q", (0, 0))
        state.does("size", *lend(sizes))
        return sizes

    def predict(self, action: object = None, dt: float = 1.0) -> None:
        size = self._size
        mean, transition, *noise = self._move(tuple(self._now()[0]), action, dt)
        growth, elapsed = (_matrix(_diagonal(noise[0]), "noise", size, size), 1.0) if noise else (self._noise, dt)
        self._state.does("follow", *lend(array("d", mean)), *lend(_matrix(transition, "transition", size, size)), *lend(growth),
                         real(elapsed), refusal="move must return the state's size")

    def correct(self, observation: Iterable[float | None] | None) -> float:
        if observation is None:
            return 0.0
        expected, seen = self._see(tuple(self._now()[0]))
        readings = _readings(observation)
        if len(readings) != len(expected):
            raise ValueError("an observation has the size that see returns")
        return self._corrected(_matrix(seen, "seen", len(readings), self._size), readings, array("d", expected))

    def _corrected(self, seen: array[float], readings: array[float], expected: array[float]) -> float:
        score = array("d", (0.0,))
        self._state.does("correct", *lend(seen), *lend(self._observation_noise), *lend(readings), *lend(expected), *lend(score),
                         refusal="observation_noise must be a covariance of the observation's size")
        return score[0]

    def belief(self) -> Belief:
        mean, covariance = self._now()
        return _believed(tuple(mean), iter_unpack(f"{self._size}d", covariance), self._size)

    def smooth_into(self, means: array[float], covariances: array[float]) -> None:
        """Write one mean and row-major covariance per state, including the initial state."""
        states = (self._sizes(self._state)[1] + 1) * self._size
        if (means is covariances or not isinstance(means, array) or not isinstance(covariances, array)
                or means.typecode != "d" or covariances.typecode != "d"
                or len(means) != states or len(covariances) != states * self._size):
            raise ValueError("provide separate double arrays for every mean and covariance since reset")
        self._state.does("smooth", *lend(means), *lend(covariances),
                         refusal="a step's covariance is not one, so its state cannot be smoothed")

    def save(self, path: FilePath) -> None:
        """Write what was believed at every step to `path`, replacing the file only once it is complete."""
        self._state.save(path)

    def restore(self, path: FilePath) -> None:
        """Go on from what `save` wrote, with the matrices and functions that this filter has."""
        saved = Handle.load("followed_state", path)
        size = self._sizes(saved)[0]
        if size != self._size:
            raise ValueError(f"the file follows a state of {size} numbers, and this filter one of {self._size}")
        self._state = saved

    def smooth(self) -> list[Belief]:
        """What each state since reset() was, given everything seen before and after it."""
        size, states = self._size, self._sizes(self._state)[1] + 1
        means, covariances = array("d", bytes(8 * states * size)), array("d", bytes(8 * states * size * size))
        self.smooth_into(means, covariances)
        rows = iter_unpack(f"{size}d", covariances)
        return [_believed(mean, rows, size) for mean in iter_unpack(f"{size}d", means)]


def _believed(mean: tuple[float, ...], rows: Iterator[tuple[float, ...]], size: int) -> Belief:
    """A belief of which the covariance is the next `size` of these rows."""
    square = tuple(islice(rows, size))
    return Belief(mean, tuple(row[place] for place, row in enumerate(square)), covariance=square)


def _readings(observation: Iterable[float | None]) -> array[float]:
    return array("d", (nan if value is None else value for value in observation))


class KalmanFilter(ExtendedKalmanFilter):
    """A state that moves and is seen in straight lines, with normal noise.

    The state moves by `transition`, plus `control` times the action where
    there is one, and is seen through `observation`. transition may be a
    function of dt, for steps of any length.
    """

    def __init__(self, transition: Matrix | Callable[[float], Matrix], observation: Iterable[Iterable[float]], *,
                 mean: Iterable[float], covariance: Covariance, noise: Covariance, observation_noise: Covariance,
                 control: Matrix | None = None) -> None:
        seen = [tuple(map(float, row)) for row in observation]
        self._transition, self._observation, self._control = transition, seen, control
        self._packed_observation: array[float] | None = None

        # The library multiplies the matrices, so no functions move or see the state.
        super().__init__(None, None,  # type: ignore[arg-type]  # as predict() and correct() are its own
                         mean=mean, covariance=covariance, noise=noise, observation_noise=observation_noise)

    def predict(self, action: Iterable[float] | None = None, dt: float = 1.0) -> None:
        size = self._size
        transition = _matrix(self._transition(dt) if callable(self._transition) else self._transition,
                             "transition", size, size)
        push = _NOTHING if action is None or self._control is None else array("d", action)
        control = _NOTHING if self._control is None or not push else _matrix(self._control, "control", size, len(push))
        self._state.does("predict", *lend(transition), *lend(self._noise), real(dt), *lend(control), *lend(push))

    def correct(self, observation: Iterable[float | None] | None) -> float:
        if observation is None:
            return 0.0
        readings = _readings(observation)
        if len(readings) != len(self._observation):
            raise ValueError("an observation has the size that see returns")
        return self._corrected(self._seen("seen"), readings, _NOTHING)

    def _seen(self, name: str) -> array[float]:
        if self._packed_observation is None:
            self._packed_observation = _matrix(self._observation, name, len(self._observation), self._size)
        return self._packed_observation

    def filter_into(self, observations: Floats, likelihoods: Floats, *, actions: Floats | None = None,
                    dt: float = 1.0) -> None:
        """Predict and correct once per row using a fixed linear model.

        Pass flat double buffers, with one log likelihood per observation row.
        A NaN marks a missing measurement. Each action row uses the control
        matrix. A time-dependent transition still uses predict() and correct().
        """
        if callable(self._transition):
            raise ValueError("filter_into requires a fixed transition matrix")
        rows, scores = lend_as("d", observations, "observations"), lend_as("d", likelihoods, "likelihoods")
        steps, width, size = len(likelihoods), len(self._observation), self._size
        if not width or len(observations) != steps * width:
            raise ValueError("provide one likelihood per observation row")
        if not steps:
            if actions is not None and len(actions):
                raise ValueError("actions require observation rows")
            return
        transition = _matrix(self._transition, "transition", size, size)
        if actions is None:
            actions = control = _NOTHING
        else:
            if self._control is None or not len(actions) or len(actions) % steps:
                raise ValueError("provide one action per row and a control matrix")
            control = _matrix(self._control, "control", size, len(actions) // steps)
        self._state.does("filter", *lend(transition), *lend(self._noise), real(dt), *lend(control), *lend(self._seen("observation")),
                         *lend(self._observation_noise), *lend_as("d", actions, "actions"), *rows, *scores,
                         refusal="invalid observation model or non-positive observation covariance")


_MOVED = CFUNCTYPE(c_int32, c_void_p, c_uint64)
_EXPECTED = CFUNCTYPE(c_int32, c_void_p, c_uint64, POINTER(c_double))


class _Candidates(Structure):
    """`ElisaLearnCandidates`."""

    _fields_: Final = [("context", c_void_p), ("moved", _MOVED), ("expected", _EXPECTED)]


def unasked(*_: object) -> None:
    """The one of the two functions that a call does not use."""


class MixtureEstimator(Uncopied, Closed, Estimator):
    """Several estimators of the same thing, trusted by how well each has expected what came.

    switch is the chance, at each step, that another of them is the right one
    from now on.
    """

    _own_copy = "copy.deepcopy"
    estimators: list[Estimator]

    def __init__(self, estimators: Iterable[Estimator], *, prior: Iterable[float] | None = None,
                 switch: float = 0.0) -> None:
        self.estimators = list(estimators)
        count = len(self.estimators)
        if not count or not 0.0 <= switch < 1.0:
            raise ValueError("MixtureEstimator needs estimators, and switch in [0, 1)")
        shares = array("d", [1.0 / count] * count if prior is None else prior)
        if len(shares) != count:
            raise ValueError("prior must give every estimator a weight")
        self._switch = switch
        self._hold(shares)

    def _hold(self, shares: array[float]) -> None:
        """Have the library keep the trust from these shares on."""
        try:
            self._trust: memoryview[float] = Handle("estimator_trust", *lend(shares)).lent("d")[0]
        except ValueError as error:
            raise ValueError("prior must give every estimator a weight") from error

    @property
    def trust(self) -> tuple[float, ...]:
        """How likely each estimator is to be the right one."""
        return tuple(self._trust)

    def save_trust(self, path: FilePath) -> None:
        """Write the trust to `path`, replacing the file only once it is complete. Save the estimators by themselves."""
        Handle("estimator_trust", *lend(self._trust)).save(path)

    def restore_trust(self, path: FilePath) -> None:
        """Trust the estimators as `save_trust` wrote it of as many, in the same order."""
        trust = Handle.load("estimator_trust", path).lent("d")[0]
        if len(trust) != len(self.estimators):
            raise ValueError(f"the file is about {len(trust)} estimators, and these are {len(self.estimators)}")
        self._trust[:] = trust

    def _share_trust(self, trust: memoryview[float]) -> None:
        """Keep the trust there from now on, where the library has it."""
        self._trust = trust

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_trust": array("d", self._trust)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._hold(state["_trust"])

    def _asked(self, moved: Callable[..., None], expected: Callable[..., None], listener: Listener) -> Any:  # noqa: ANN401 - a pointer
        """What the library calls for each estimator in turn. What one of them raises ends the call."""
        self._checked()
        return byref(_Candidates(None, _MOVED(listener.heeding(moved)), _EXPECTED(listener.heeding(expected))))

    def predict(self, action: object = None, dt: float = 1.0) -> None:
        def moved(place: int) -> None:
            self.estimators[place].predict(action, dt)

        listener = Listener()
        status = quick("trust_predict")(*lend(self._trust), real(self._switch), self._asked(moved, unasked, listener))
        listener.raise_failure()
        done(status)

    def correct(self, observation: object) -> float:
        """Let every estimator take in what was seen, and return its log likelihood, or NaN where none allows it."""
        def expected(place: int, found: Any) -> None:  # noqa: ANN401 - a pointer
            found[0] = self.estimators[place].correct(observation)

        listener, score = Listener(), array("d", (0.0,))
        status = quick("trust_correct")(*lend(self._trust), self._asked(unasked, expected, listener), *lend(score))
        listener.raise_failure()
        if status == _IMPOSSIBLE:
            return nan
        done(status)
        return score[0]

    def combine_into(self, likelihoods: array[float], scores: array[float], *, block: int | None = None) -> None:
        """Update trust from member-major log likelihoods without advancing members.

        Each consecutive block holds one row per member, with block steps
        per row. By default the entire sequence is one block.
        Each step includes switching. On failure trust stays unchanged and
        scores may contain a partial result.
        """
        width = self._validate_batch(likelihoods, scores, block)
        if scores:
            self._combine(lend(likelihoods), lend(scores), width)

    def prepare_combination(self, likelihoods: array[float], scores: array[float], *,
                            block: int | None = None) -> Callable[[], None]:
        """Bind reusable arrays and return a zero-argument trust update.

        Fill the likelihoods in place before each call. Both buffers stay
        fixed in size until the returned operation is released.
        """
        width = self._validate_batch(likelihoods, scores, block)
        if not scores:
            raise ValueError("a prepared batch must contain at least one step")
        return partial(self._combine, lend(likelihoods), lend(scores), width)

    def _checked(self) -> None:
        if len(self.estimators) != len(self._trust):
            raise ValueError("each estimator needs a trust weight")

    def _validate_batch(self, likelihoods: array[float], scores: array[float], block: SupportsIndex | None) -> int:
        self._checked()
        if (likelihoods is scores or not isinstance(likelihoods, array) or not isinstance(scores, array)
                or likelihoods.typecode != "d" or scores.typecode != "d"
                or len(likelihoods) != len(self._trust) * len(scores)):
            raise ValueError("provide separate double arrays with one likelihood row per estimator")
        if block is not None:
            block = index(block)
            if block <= 0 or len(scores) % block:
                raise ValueError("block must be positive and divide the number of steps")
        return block or len(scores)

    def _combine(self, rows: tuple[Any, Any], output: tuple[Any, Any], width: int) -> None:
        self._checked()
        done(quick("trust_combine_blocks")(*lend(self._trust), real(self._switch), *rows, whole(width), *output),
             refusal="mixture evidence could not be normalized")

    def belief(self) -> Belief:
        """The estimators' beliefs, averaged by trust. Where they differ, that adds to the variance."""
        beliefs = [estimator.belief() for estimator in self.estimators]

        mean, variance = pooled([belief.mean for belief in beliefs], [belief.variance for belief in beliefs], self._trust)
        chances, _ = pooled([belief.probabilities for belief in beliefs], [], self._trust)
        return Belief(mean, variance, chances)

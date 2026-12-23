"""Estimators of hidden states, behind one interface."""

from __future__ import annotations

from array import array
from functools import partial
from itertools import islice
from math import isnan, nan
from operator import index
from random import Random
from struct import iter_unpack
from typing import TYPE_CHECKING, Any, NamedTuple, SupportsIndex, TypeVar, Union

from .._layers import _cpu_backend
from ._pooling import pooled

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence

    from typing_extensions import Buffer

    from .._types import Floats, LentRecord

    Matrix = Sequence[Sequence[float]]
    # A covariance, or the variances along one.
    Covariance = Union[Iterable[float], Iterable[Iterable[float]]]
    Guess = tuple[float, ...]
    Moved = Union[tuple[Iterable[float], Matrix], tuple[Iterable[float], Matrix, Covariance]]
    Kept = TypeVar("Kept")

_NOTHING = array("d")
# Where a track says for how many steps it has room and how many there have been, and where its belief begins.
_ROOM, _STEPS, _BELIEF = 1, 2, 3
_LEAST_ROOM = 16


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


class CategoricalFilter(Estimator):
    """Which of a few situations one is in, by Bayes' rule.

    transition[i][j] is the probability of going from situation i to j, or a
    mapping from each action to such a matrix. chances[i][o] is the
    probability of observing o in situation i, or a mapping from actions too,
    where what is seen depends on the action just taken.
    """

    def __init__(self, transition: Matrix | dict[Any, Matrix], chances: Matrix | dict[Any, Matrix],
                 prior: Iterable[float] | None = None) -> None:
        transitions = transition if isinstance(transition, dict) else {None: transition}
        given = chances if isinstance(chances, dict) else {None: chances}
        size = len(next(iter(given.values())))
        self._prior = array("d", [1.0 / size] * size if prior is None else prior)
        self._transitions = {key: _matrix(rows, "transition", size, size) for key, rows in transitions.items()}
        self._chances = {key: [tuple(map(float, row)) for row in rows] for key, rows in given.items()}
        if abs(sum(self._prior) - 1.0) > 1e-6 or len(self._prior) != size:
            raise ValueError("prior must give every situation a probability")
        self._action: Hashable = None
        self._next_belief = array("d", [0.0]) * size
        self._later = self._next_belief[:]
        self._sensors: list[LentRecord] = []
        self._sensor_ids: dict[tuple[Hashable, Hashable], int] = {}
        self._columns: dict[Hashable, array[float]] = {}
        self._fixed_actions = array("I")
        self.reset()

    def reset(self) -> None:
        self._belief = self._prior[:]

    def predict(self, action: Hashable = None, dt: float = 1.0) -> None:
        if dt != int(dt) or dt < 0:
            raise ValueError("situations change in whole steps")
        self._action = action
        transition = _of(self._transitions, action)
        steps = int(dt)
        if not steps:
            return
        if not _cpu_backend().advance_belief_steps(self._belief, transition, steps, self._next_belief):
            raise ValueError("transition must be square and match the belief")
        if steps % 2:
            self._belief, self._next_belief = self._next_belief, self._belief

    def correct(self, observation: SupportsIndex | None) -> float:
        if observation is None:
            return 0.0
        return self.weigh([row[observation] for row in _of(self._chances, self._action)])

    def weigh(self, likelihoods: Iterable[float]) -> float:
        """Take in how likely each situation made what was seen, and return the log likelihood of it."""
        found = _cpu_backend().weigh_belief(self._belief, array("d", likelihoods))
        if isnan(found):
            raise ValueError("no situation allows this observation")
        return found

    def belief(self) -> Belief:
        return Belief(probabilities=tuple(self._belief))

    def entropy(self) -> float:
        """How undecided the belief is, in nats."""
        return _cpu_backend().belief_entropy(self._belief)

    def smooth(self, observations: Iterable[SupportsIndex | None],
               actions: Iterable[Hashable] | None = None) -> list[tuple[float, ...]]:
        """The probabilities of each step's situation given every observation, before and after it."""
        observations = list(observations)
        actions = [None] * len(observations) if actions is None else list(actions)
        if len(actions) != len(observations):
            raise ValueError("provide one action per observation")
        self.reset()
        if not observations:
            return []
        size = len(self._belief)
        sensors, codes = array("I"), array("I")
        for action, observation in zip(actions, observations):
            sensor = self._sensor(action, observation is not None)
            sensors.append(sensor)
            if observation is None:
                codes.append(0)
            else:
                width = len(self._sensors[sensor]["columns"]) // size
                column = index(observation)
                if not -width <= column < width:
                    raise IndexError("observation index out of range")
                codes.append(1 + column % width)
        rows = array("d", [0.0]) * (len(actions) * size)
        self._action = actions[-1]
        if not _cpu_backend().smooth_belief(self._belief, self._sensors, sensors, codes, rows,
                                            self._later, self._next_belief):
            raise ValueError("no situation allows this observation")
        return list(iter_unpack(f"{size}d", rows))

    def smooth_into(self, codes: array[int] | memoryview[int], rows: Floats, *, action: Hashable = None) -> None:
        """Smooth a fixed-action sequence into a flat float64 output buffer.

        Supply contiguous uint32 codes, zero for missing and one plus the
        observation index otherwise. Each output row holds one probability
        per state. The filter restarts from its prior on each call.
        """
        if len(rows) != len(codes) * len(self._prior):
            raise ValueError("provide one probability per state and step")
        if not len(codes):
            self.reset()
            return
        sensor = self._sensor(action, False)
        if len(self._fixed_actions) != len(codes) or self._fixed_actions[0] != sensor:
            self._fixed_actions = array("I", [sensor]) * len(codes)
        self._belief[:] = self._prior
        self._action = action
        if not _cpu_backend().smooth_belief(self._belief, self._sensors, self._fixed_actions, codes, rows,
                                            self._later, self._next_belief):
            raise ValueError("invalid observation code or impossible observation")

    def _sensor(self, action: Hashable, observed: bool) -> int:
        """Share each transition and observation table across the sequence."""
        move = action if action in self._transitions else None
        see = action if action in self._chances else None
        if observed and see not in self._chances:
            raise KeyError(see)
        key = move, see
        if key not in self._sensor_ids:
            if see not in self._columns:
                if see not in self._chances and not observed:
                    self._columns[see] = array("d")
                else:
                    rows = self._chances[see]
                    if len(rows) != len(self._prior) or any(len(row) != len(rows[0]) for row in rows):
                        raise ValueError("chances must give every situation the same number of outcomes")
                    self._columns[see] = array("d", (value for column in zip(*rows) for value in column))
            sensor = dict(transition=self._transitions[move], columns=self._columns[see])
            self._sensor_ids[key] = len(self._sensors)
            self._sensors.append(sensor)
        return self._sensor_ids[key]


def _of(matrices: dict[Any, Kept], action: Hashable) -> Kept:
    return matrices[action] if action in matrices else matrices[None]


class ExtendedKalmanFilter(Estimator):
    """A state that moves and is seen by functions that are nearly straight.

    move(mean, action, dt) returns where the state goes and the matrix of how
    each number of that changes with each number of the state, and may return
    the noise of the move as a third; see(mean) returns the same two for what
    is observed. noise and observation_noise are covariances, or the
    variances along one. A number of an observation that is None or not a
    number is missing.
    """

    def __init__(self, move: Callable[[tuple[float, ...], Any, float], Moved],
                 see: Callable[[tuple[float, ...]], tuple[Sequence[float], Matrix]], *, mean: Iterable[float],
                 covariance: Covariance, noise: Covariance, observation_noise: Covariance) -> None:
        self._move, self._see = move, see
        start = array("d", map(float, mean))
        size = self._size = len(start)
        self._noise = _matrix(_diagonal(noise), "noise", size, size)
        self._observation_noise = _matrix(_diagonal(observation_noise), "observation_noise")
        # The library keeps what it believed at every step in this array, which begins with the size of the state, how
        # many steps there is room for, how many there have been, and what is believed now.
        self._track = array("d", bytes(8 * _cpu_backend().track_cells(size, 0)))
        if _cpu_backend().track_begin(self._track, 0, start, _matrix(_diagonal(covariance), "covariance", size, size)):
            raise ValueError("mean and covariance must be those of a state")

    def reset(self) -> None:
        _cpu_backend().track_restart(self._track)

    def _make_room(self, more: int) -> None:
        """Move the track into a longer array where there is no room for so many more steps."""
        steps, room = int(self._track[_STEPS]) + more, int(self._track[_ROOM])
        if steps > room:
            room = max(steps, 2 * room, _LEAST_ROOM)
            larger = array("d", bytes(8 * _cpu_backend().track_cells(self._size, room)))
            _cpu_backend().track_move(self._track, larger, room)
            self._track = larger

    def predict(self, action: object = None, dt: float = 1.0) -> None:
        size = self._size
        mean, transition, *noise = self._move(self._mean(), action, dt)
        growth, elapsed = (_matrix(_diagonal(noise[0]), "noise", size, size), 1.0) if noise else (self._noise, dt)
        self._make_room(1)
        if _cpu_backend().track_follow(self._track, array("d", mean), _matrix(transition, "transition", size, size),
                                       growth, elapsed):
            raise ValueError("move must return the state's size")

    def correct(self, observation: Iterable[float | None] | None) -> float:
        if observation is None:
            return 0.0
        expected, seen = self._see(self._mean())
        readings = _readings(observation)
        if len(readings) != len(expected):
            raise ValueError("an observation has the size that see returns")
        return self._corrected(_matrix(seen, "seen", len(readings), self._size), readings, array("d", expected))

    def _corrected(self, seen: array[float], readings: array[float], expected: array[float]) -> float:
        score = array("d", [0.0])
        if _cpu_backend().track_correct(self._track, seen, self._observation_noise, readings, expected, score):
            raise ValueError("observation_noise must be a covariance of the observation's size")
        return score[0]

    def _mean(self) -> tuple[float, ...]:
        return tuple(self._track[_BELIEF:_BELIEF + self._size])

    def belief(self) -> Belief:
        size, first = self._size, _BELIEF + self._size
        return _believed(self._mean(), iter_unpack(f"{size}d", self._track[first:first + size * size]), size)

    def smooth_into(self, means: array[float], covariances: array[float]) -> None:
        """Write one mean and row-major covariance per state, including the initial state."""
        states = (int(self._track[_STEPS]) + 1) * self._size
        if (means is covariances or not isinstance(means, array) or not isinstance(covariances, array)
                or means.typecode != "d" or covariances.typecode != "d"
                or len(means) != states or len(covariances) != states * self._size):
            raise ValueError("provide separate double arrays for every mean and covariance since reset")
        if _cpu_backend().track_smooth(self._track, means, covariances):
            raise ValueError("a step's covariance is not one, so its state cannot be smoothed")

    def smooth(self) -> list[Belief]:
        """What each state since reset() was, given everything seen before and after it."""
        size, states = self._size, int(self._track[_STEPS]) + 1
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
        self._make_room(1)
        _cpu_backend().track_predict(self._track, transition, self._noise, dt, control, push)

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
        self._make_room(steps)
        if _cpu_backend().track_filter(self._track, transition, self._noise, dt, control, self._seen("observation"),
                                       self._observation_noise, actions, observations, likelihoods):
            raise ValueError("invalid observation model or non-positive observation covariance")


class ParticleWalk:
    """Scalar random walks with independent increments and Gaussian observations."""

    def __init__(self, guesses: Iterable[float], *, variance: float, renew: float = 0.5) -> None:
        self._states = array("d", guesses)
        count = len(self._states)
        if not count or not 0.0 < variance < float("inf") or not 0.0 <= renew <= 1.0:
            raise ValueError("provide particles, positive finite observation variance and renew in [0, 1]")
        self._variance, self._renew = variance, renew
        self._weights = array("d", [1.0 / count]) * count
        self._evidence = array("d", [0.0]) * count
        self._chosen = array("I", [0]) * count
        self._snapshot = array("d", [0.0]) * count

    def filter_into(self, increments: array[float], readings: array[float], draws: array[float],
                    scores: array[float]) -> None:
        """Advance one row of increments per reading. NaN readings skip correction.

        Each observed step uses one systematic resampling draw in [0, 1).
        On correction failure, predictions and earlier updates remain applied.
        """
        if any(not isinstance(values, array) or values.typecode != "d"
               for values in (increments, readings, draws, scores)):
            raise TypeError("provide double arrays")
        if scores is increments or scores is readings or scores is draws:
            raise ValueError("scores must be separate from inputs")
        if not _cpu_backend().particle_walk(self._states, self._weights, increments, readings, draws,
                                             self._variance, self._renew, scores, self._evidence,
                                             self._chosen, self._snapshot):
            raise ValueError("invalid particle buffer lengths, draw or observation likelihood")

    @property
    def guesses(self) -> tuple[tuple[float, float], ...]:
        """Scalar states paired with their weights, in particle order."""
        return tuple(zip(self._states, self._weights))


class ParticleFilter(Estimator):
    """A belief of any shape, held as many guesses of the state.

    move(guess, action, dt, random) returns where one guess goes, drawn at
    random, and likelihood(observation, guess) the log likelihood of what was
    seen. Guesses are drawn anew from the likelier ones once only the share
    `renew` of them still counts.
    """

    def __init__(self, guesses: Iterable[Iterable[float]], move: Callable[[Guess, Any, float, Random], Iterable[float]],
                 likelihood: Callable[[Any, Guess], float], *, renew: float = 0.5, seed: int = 0) -> None:
        self._guesses = [tuple(map(float, guess)) for guess in guesses]
        if not self._guesses or not 0.0 <= renew <= 1.0:
            raise ValueError("ParticleFilter needs guesses, and renew in [0, 1]")
        self._move, self._likelihood, self._renew = move, likelihood, renew
        self._random = Random(seed)
        self._weights = array("d", [1.0 / len(self._guesses)]) * len(self._guesses)
        self._evidence = array("d", [0.0]) * len(self._guesses)
        self._chosen = array("I", [0]) * len(self._guesses)
        self._outcome = array("d", [0.0, 0.0])

    def predict(self, action: object = None, dt: float = 1.0) -> None:
        self._guesses = [tuple(self._move(guess, action, dt, self._random)) for guess in self._guesses]

    def correct(self, observation: object) -> float:
        if observation is None:
            return 0.0
        for index, weight in enumerate(self._weights):
            self._evidence[index] = self._likelihood(observation, self._guesses[index]) if weight > 0.0 else 0.0
        if _cpu_backend().weigh_guesses(self._weights, self._evidence, self._renew, self._random.random(), self._chosen,
                                        self._outcome):
            raise ValueError("no guess allows this observation")
        score, renewed = self._outcome
        if renewed:
            self._guesses = [self._guesses[place] for place in self._chosen]
        return score

    def belief(self) -> Belief:
        return Belief(*pooled(self._guesses, [], self._weights))

    @property
    def guesses(self) -> tuple[tuple[Guess, float], ...]:
        """The guesses and their weights."""
        return tuple(zip(self._guesses, self._weights))


class MixtureEstimator(Estimator):
    """Several estimators of the same thing, trusted by how well each has expected what came.

    switch is the chance, at each step, that another of them is the right one
    from now on.
    """

    def __init__(self, estimators: Iterable[Estimator], *, prior: Iterable[float] | None = None,
                 switch: float = 0.0) -> None:
        self.estimators: list[Estimator] = list(estimators)
        count = len(self.estimators)
        if not count or not 0.0 <= switch < 1.0:
            raise ValueError("MixtureEstimator needs estimators, and switch in [0, 1)")
        self._trust = array("d", [1.0 / count] * count if prior is None else prior)
        if len(self._trust) != count:
            raise ValueError("prior must give every estimator a weight")
        self._evidence = array("d", [0.0]) * count
        self._scratch: array[float] | None = None
        self._switch = switch

    @property
    def trust(self) -> tuple[float, ...]:
        """How likely each estimator is to be the right one."""
        return tuple(self._trust)

    def predict(self, action: object = None, dt: float = 1.0) -> None:
        if self._switch and len(self._trust) > 1:
            _cpu_backend().switch_trust(self._trust, self._switch)
        for estimator in self.estimators:
            estimator.predict(action, dt)

    def correct(self, observation: object) -> float:
        if len(self.estimators) != len(self._trust):
            raise ValueError("each estimator needs a trust weight")
        for index, estimator in enumerate(self.estimators):
            self._evidence[index] = estimator.correct(observation)
        found = _cpu_backend().combine_evidence(self._trust, self._evidence)
        self._trust, self._evidence = self._evidence, self._trust
        return found

    def combine_into(self, likelihoods: array[float], scores: array[float], *, block: int | None = None) -> None:
        """Update trust from member-major log likelihoods without advancing members.

        Each consecutive block holds one row per member, with block steps
        per row. By default the entire sequence is one block.
        Each step includes switching. On failure trust stays unchanged and
        scores may contain a partial result.
        """
        width = self._validate_batch(likelihoods, scores, block)
        if scores:
            self._combine(_cpu_backend().combine_sequence, likelihoods, scores, width)

    def prepare_combination(self, likelihoods: array[float], scores: array[float], *,
                            block: int | None = None) -> Callable[[], None]:
        """Bind reusable arrays and return a zero-argument trust update.

        Fill the likelihoods in place before each call. Both buffers stay
        fixed in size until the returned operation is released.
        """
        width = self._validate_batch(likelihoods, scores, block)
        if not scores:
            raise ValueError("a prepared batch must contain at least one step")
        rows, output = memoryview(likelihoods), memoryview(scores)
        kernel = _cpu_backend().combine_sequence
        return partial(self._combine, kernel, rows, output, width)

    def _validate_batch(self, likelihoods: array[float], scores: array[float], block: SupportsIndex | None) -> int:
        count = len(self._trust)
        if len(self.estimators) != count:
            raise ValueError("each estimator needs a trust weight")
        if (likelihoods is scores or not isinstance(likelihoods, array) or not isinstance(scores, array)
                or likelihoods.typecode != "d" or scores.typecode != "d"
                or len(likelihoods) != count * len(scores)):
            raise ValueError("provide separate double arrays with one likelihood row per estimator")
        if block is not None:
            block = index(block)
            if block <= 0 or len(scores) % block:
                raise ValueError("block must be positive and divide the number of steps")
        if self._scratch is None:
            self._scratch = array("d", [0.0]) * count
        return block or len(scores)

    def _combine(self, kernel: Callable[..., bool], rows: Buffer, output: Buffer, width: int) -> None:
        if len(self.estimators) != len(self._trust):
            raise ValueError("each estimator needs a trust weight")
        if not kernel(self._trust, self._switch, rows, self._scratch, output, width, self._evidence):
            raise ValueError("mixture evidence could not be normalized")
        self._trust, self._evidence = self._evidence, self._trust

    def belief(self) -> Belief:
        """The estimators' beliefs, averaged by trust. Where they differ, that adds to the variance."""
        beliefs = [estimator.belief() for estimator in self.estimators]

        mean, variance = pooled([belief.mean for belief in beliefs], [belief.variance for belief in beliefs], self._trust)
        chances, _ = pooled([belief.probabilities for belief in beliefs], [], self._trust)
        return Belief(mean, variance, chances)

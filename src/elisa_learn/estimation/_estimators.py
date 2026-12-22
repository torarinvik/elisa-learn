"""Estimators of hidden states, behind one interface."""

from __future__ import annotations

from array import array
from functools import partial
from itertools import chain, islice
from math import isnan, nan
from operator import index
from random import Random
from struct import iter_unpack
from typing import TYPE_CHECKING, NamedTuple

from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Sequence

    Matrix = Sequence[Sequence[float]]

_NOTHING = array("d")


class Belief(NamedTuple):
    """What an estimator believes.

    mean and variance are its best guess of each number of the state and how
    unsure that is. probabilities holds one for each situation where there are
    a few of those instead, and covariance how the numbers' errors go together
    where that is known.
    """

    mean: tuple = ()
    variance: tuple = ()
    probabilities: tuple = ()
    covariance: tuple = ()


class Estimator:
    """Follows something that cannot be seen outright.

    predict() moves the belief on, after `action` and over `dt`. correct()
    takes in an observation, or None where there was none, and returns its log
    likelihood. Predicting without correcting leaves the belief less sure.
    """

    def predict(self, action=None, dt: float = 1.0) -> None:
        raise NotImplementedError

    def correct(self, observation) -> float:
        raise NotImplementedError

    def belief(self) -> Belief:
        raise NotImplementedError


def _matrix(rows, name, height=None, width=None):
    rows = [tuple(map(float, row)) for row in rows]
    found = len(rows[0]) if rows else 0
    if not found or any(len(row) != found for row in rows) or (height or len(rows)) != len(rows) or (
            width or found) != found:
        raise ValueError(f"{name} has the wrong shape")
    return array("d", (value for row in rows for value in row))


def _diagonal(values):
    """A square matrix from its rows, or from the numbers along its diagonal."""
    values = list(values)
    if values and not hasattr(values[0], "__iter__"):
        values = [[float(value) if row == column else 0.0 for column in range(len(values))]
                  for row, value in enumerate(values)]
    return values


class CategoricalFilter(Estimator):
    """Which of a few situations one is in, by Bayes' rule.

    transition[i][j] is the probability of going from situation i to j, or a
    mapping from each action to such a matrix. chances[i][o] is the
    probability of observing o in situation i, or a mapping from actions too,
    where what is seen depends on the action just taken.
    """

    def __init__(self, transition, chances, prior=None):
        self._transitions = transition if isinstance(transition, dict) else {None: transition}
        self._chances = chances if isinstance(chances, dict) else {None: chances}
        size = len(next(iter(self._chances.values())))
        self._prior = array("d", [1.0 / size] * size if prior is None else prior)
        self._transitions = {key: _matrix(rows, "transition", size, size) for key, rows in self._transitions.items()}
        self._chances = {key: [tuple(map(float, row)) for row in rows] for key, rows in self._chances.items()}
        if abs(sum(self._prior) - 1.0) > 1e-6 or len(self._prior) != size:
            raise ValueError("prior must give every situation a probability")
        self._action = None
        self._next_belief = array("d", [0.0]) * size
        self._later = self._next_belief[:]
        self._sensors, self._sensor_ids = [], {}
        self._columns = {}
        self._fixed_actions = array("I")
        self.reset()

    def reset(self) -> None:
        self._belief = self._prior[:]
        self._history = []

    def predict(self, action=None, dt: float = 1.0) -> None:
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

    def correct(self, observation) -> float:
        if observation is None:
            return 0.0
        return self.weigh([row[observation] for row in _of(self._chances, self._action)])

    def weigh(self, likelihoods) -> float:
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

    def smooth(self, observations, actions=None) -> list[tuple]:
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

    def smooth_into(self, codes, rows, *, action=None) -> None:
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

    def _sensor(self, action, observed):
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


def _of(matrices, action):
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

    def __init__(self, move, see, *, mean, covariance, noise, observation_noise):
        self._move, self._see = move, see
        self._start = [float(value) for value in mean]
        size = len(self._start)
        self._start_covariance = _matrix(_diagonal(covariance), "covariance", size, size)
        self._noise = _matrix(_diagonal(noise), "noise", size, size)
        self._observation_noise = _matrix(_diagonal(observation_noise), "observation_noise")
        self.reset()

    def reset(self) -> None:
        self._state = dict(mean=array("d", self._start), covariance=self._start_covariance[:])
        self._filtered = dict(mean=array("d"), covariance=array("d"))
        self._expected = {name: values[:] for name, values in self._state.items()}
        # Entry zero has no incoming transition.
        self._moves = array("d", [0.0]) * len(self._start_covariance)

    def predict(self, action=None, dt: float = 1.0) -> None:
        size = len(self._start)
        mean, transition, *noise = self._move(tuple(self._state["mean"]), action, dt)
        moved = _matrix(transition, "transition", size, size)
        growth = _matrix(_diagonal(noise[0]), "noise", size, size) if noise else (
            self._noise if dt == 1.0 else array("d", (value * dt for value in self._noise)))
        predicted = array("d", mean)
        if len(predicted) != size:
            raise ValueError("move must return the state's size")
        for name in ("mean", "covariance"):
            self._filtered[name].extend(self._state[name])
        self._state["mean"] = predicted
        if not _cpu_backend().kalman_spread(self._state, moved, growth):
            raise ValueError("move must return the state's size")
        self._moves.extend(moved)
        for name in ("mean", "covariance"):
            self._expected[name].extend(self._state[name])

    def correct(self, observation) -> float:
        if observation is None:
            return 0.0
        expected, seen = self._see(tuple(self._state["mean"]))
        wanted = [float("nan") if value is None else float(value) for value in observation]
        if len(wanted) != len(expected):
            raise ValueError("an observation has the size that see returns")
        miss = array("d", (value - guess for value, guess in zip(wanted, expected)))
        found = _cpu_backend().kalman_correct(self._state, miss, _matrix(seen, "seen", len(miss), len(self._start)),
                                              self._observation_noise)
        if isnan(found):
            raise ValueError("observation_noise must be a covariance of the observation's size")
        return found

    def belief(self) -> Belief:
        size, covariance = len(self._start), self._state["covariance"]
        rows = tuple(tuple(covariance[row * size:(row + 1) * size]) for row in range(size))
        return Belief(tuple(self._state["mean"]), tuple(rows[place][place] for place in range(size)),
                      covariance=rows)

    def smooth_into(self, means, covariances) -> None:
        """Write one mean and row-major covariance per state, including the initial state."""
        if (means is covariances or not isinstance(means, array) or not isinstance(covariances, array)
                or means.typecode != "d" or covariances.typecode != "d"
                or len(means) != len(self._expected["mean"]) or len(covariances) != len(self._expected["covariance"])):
            raise ValueError("provide separate double arrays for every mean and covariance since reset")
        if not _cpu_backend().kalman_smooth_into(self._filtered, self._state, self._expected, self._moves,
                                                means, covariances):
            raise ValueError("a step's covariance is not one, so its state cannot be smoothed")

    def smooth(self) -> list[Belief]:
        """What each state since reset() was, given everything seen before and after it."""
        size = len(self._start)
        means = array("d", [0.0]) * len(self._expected["mean"])
        covariances = array("d", [0.0]) * len(self._expected["covariance"])
        self.smooth_into(means, covariances)
        rows = iter_unpack(f"{size}d", covariances)
        beliefs = []
        for mean in iter_unpack(f"{size}d", means):
            square = tuple(islice(rows, size))
            beliefs.append(Belief(mean, tuple(row[i] for i, row in enumerate(square)), covariance=square))
        return beliefs


class _LinearHistory:
    """Storage for one fixed trajectory, reusable after the filter resets."""

    def __init__(self, steps, transition, initial):
        self.steps = steps
        self.transition = transition.tobytes()
        self.filtered = {name: array("d", [0.0]) * (steps * len(values)) for name, values in initial.items()}
        self.expected = {name: values * (steps + 1) for name, values in initial.items()}
        self.moves = transition * (steps + 1)

    def matches(self, steps, transition):
        # A caller may have mutated the original matrix between batches.
        return self.steps == steps and self.transition == transition.tobytes()


class KalmanFilter(ExtendedKalmanFilter):
    """A state that moves and is seen in straight lines, with normal noise.

    The state moves by `transition`, plus `control` times the action where
    there is one, and is seen through `observation`. transition may be a
    function of dt, for steps of any length.
    """

    def __init__(self, transition, observation, *, mean, covariance, noise, observation_noise, control=None):
        seen = [tuple(map(float, row)) for row in observation]
        self._transition, self._observation, self._control = transition, seen, control
        self._packed_observation = None
        self._batch = None

        # The library multiplies the matrices, so no functions move or see the state.
        super().__init__(None, None, mean=mean, covariance=covariance, noise=noise, observation_noise=observation_noise)

    def predict(self, action=None, dt: float = 1.0) -> None:
        self._batch = None
        size = len(self._start)
        transition = _matrix(self._transition(dt) if callable(self._transition) else self._transition,
                             "transition", size, size)
        push = _NOTHING if action is None or self._control is None else array("d", action)
        control = _matrix(self._control, "control", size, len(push)) if push else _NOTHING
        noise = self._noise if dt == 1.0 else array("d", (value * dt for value in self._noise))
        for name, values in self._state.items():
            self._filtered[name].extend(values)
        _cpu_backend().kalman_predict(self._state, transition, control, push, noise)
        self._moves.extend(transition)
        for name, values in self._state.items():
            self._expected[name].extend(values)

    def correct(self, observation) -> float:
        if observation is None:
            return 0.0
        width = len(self._observation)
        readings = array("d", (nan if value is None else value for value in observation))
        if len(readings) != width:
            raise ValueError("an observation has the size that see returns")
        if self._packed_observation is None:
            self._packed_observation = _matrix(self._observation, "seen", width, len(self._start))
        found = _cpu_backend().kalman_observe(self._state, self._packed_observation, readings, self._observation_noise)
        if isnan(found):
            raise ValueError("observation_noise must be a covariance of the observation's size")
        return found

    def filter_into(self, observations, likelihoods, *, actions=None, dt=1.0) -> None:
        """Predict and correct once per row using a fixed linear model.

        Pass flat double buffers, with one log likelihood per observation row.
        A NaN marks a missing measurement. Each action row uses the control
        matrix. A time-dependent transition still uses predict() and correct().
        """
        if callable(self._transition):
            raise ValueError("filter_into requires a fixed transition matrix")
        steps, width, size = len(likelihoods), len(self._observation), len(self._start)
        if not width or len(observations) != steps * width:
            raise ValueError("provide one likelihood per observation row")
        if not steps:
            if actions is not None and len(actions):
                raise ValueError("actions require observation rows")
            return
        transition = _matrix(self._transition, "transition", size, size)
        if actions is None:
            actions, control = array("d"), array("d")
        else:
            if self._control is None or not len(actions) or len(actions) % steps:
                raise ValueError("provide one action per row and a control matrix")
            control = _matrix(self._control, "control", size, len(actions) // steps)
        if self._packed_observation is None:
            self._packed_observation = _matrix(self._observation, "observation", width, size)
        model = dict(transition=transition, control=control, observation=self._packed_observation,
                     noise=self._noise if dt == 1.0 else array("d", (value * dt for value in self._noise)),
                     observation_noise=self._observation_noise)
        # Publish the batch only after every correction succeeds.
        state = {name: values[:] for name, values in self._state.items()}
        first = not self._filtered["mean"]
        if first:
            if self._batch is None or not self._batch.matches(steps, transition):
                self._batch = _LinearHistory(steps, transition, self._expected)
            filtered = self._batch.filtered
            expected = {name: memoryview(values)[len(state[name]):] for name, values in self._batch.expected.items()}
        else:
            filtered = {name: array("d", [0.0]) * (steps * len(values)) for name, values in state.items()}
            expected = {name: values[:] for name, values in filtered.items()}
        try:
            if not _cpu_backend().kalman_filter_sequence(state, model, actions, observations, filtered, expected,
                                                         likelihoods):
                raise ValueError("invalid observation model or non-positive observation covariance")
        finally:
            # A retained traceback must not pin the history against future appends.
            if first:
                for view in expected.values():
                    view.release()
        if first:
            self._filtered, self._expected, self._moves = filtered, self._batch.expected, self._batch.moves
        else:
            self._batch = None
            for name in state:
                self._filtered[name].extend(filtered[name])
                self._expected[name].extend(expected[name])
            self._moves.extend(transition * steps)
        self._state = state


def _pooled(means: list[tuple[float, ...]], variances: list[tuple[float, ...]],
            weights: array[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The mean and variance of estimates, one row each, that count by `weights`. The rows' own variances add to it."""
    width = min(map(len, means))
    if not width:
        return (), ()
    mean, variance = array("d", bytes(8 * width)), array("d", bytes(8 * width))
    if not _cpu_backend().pool_beliefs(array("d", chain.from_iterable(means)), array("d", chain.from_iterable(variances)),
                                       weights, mean, variance):
        raise ValueError("estimates of one state have one size")
    # Estimators that give no variance have none together either.
    return tuple(mean), () if variances and not any(variances) else tuple(variance)


class ParticleWalk:
    """Scalar random walks with independent increments and Gaussian observations."""

    def __init__(self, guesses, *, variance: float, renew: float = 0.5):
        self._states = array("d", guesses)
        count = len(self._states)
        if not count or not 0.0 < variance < float("inf") or not 0.0 <= renew <= 1.0:
            raise ValueError("provide particles, positive finite observation variance and renew in [0, 1]")
        self._variance, self._renew = variance, renew
        self._weights = array("d", [1.0 / count]) * count
        self._evidence = array("d", [0.0]) * count
        self._chosen = array("I", [0]) * count
        self._snapshot = array("d", [0.0]) * count

    def filter_into(self, increments, readings, draws, scores) -> None:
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
    def guesses(self):
        """Scalar states paired with their weights, in particle order."""
        return tuple(zip(self._states, self._weights))


class ParticleFilter(Estimator):
    """A belief of any shape, held as many guesses of the state.

    move(guess, action, dt, random) returns where one guess goes, drawn at
    random, and likelihood(observation, guess) the log likelihood of what was
    seen. Guesses are drawn anew from the likelier ones once only the share
    `renew` of them still counts.
    """

    def __init__(self, guesses, move, likelihood, *, renew: float = 0.5, seed: int = 0):
        self._guesses = [tuple(map(float, guess)) for guess in guesses]
        if not self._guesses or not 0.0 <= renew <= 1.0:
            raise ValueError("ParticleFilter needs guesses, and renew in [0, 1]")
        self._move, self._likelihood, self._renew = move, likelihood, renew
        self._random = Random(seed)
        self._weights = array("d", [1.0 / len(self._guesses)]) * len(self._guesses)
        self._evidence = array("d", [0.0]) * len(self._guesses)
        self._chosen = array("I", [0]) * len(self._guesses)

    def predict(self, action=None, dt: float = 1.0) -> None:
        self._guesses = [tuple(self._move(guess, action, dt, self._random)) for guess in self._guesses]

    def correct(self, observation) -> float:
        if observation is None:
            return 0.0
        for index, weight in enumerate(self._weights):
            self._evidence[index] = self._likelihood(observation, self._guesses[index]) if weight > 0.0 else 0.0
        backend = _cpu_backend()
        found = backend.combine_evidence(self._weights, self._evidence)
        if isnan(found):
            raise ValueError("no guess allows this observation")
        self._weights, self._evidence = self._evidence, self._weights
        worth = backend.resample_guesses(self._weights, self._random.random(), self._chosen)
        if worth < self._renew * len(self._weights):
            self._guesses = [self._guesses[place] for place in self._chosen]
            self._weights = array("d", [1.0 / len(self._guesses)]) * len(self._guesses)
        return found

    def belief(self) -> Belief:
        return Belief(*_pooled(self._guesses, [], self._weights))

    @property
    def guesses(self):
        """The guesses and their weights."""
        return tuple(zip(self._guesses, self._weights))


class MixtureEstimator(Estimator):
    """Several estimators of the same thing, trusted by how well each has expected what came.

    switch is the chance, at each step, that another of them is the right one
    from now on.
    """

    def __init__(self, estimators, *, prior=None, switch: float = 0.0):
        self.estimators = list(estimators)
        count = len(self.estimators)
        if not count or not 0.0 <= switch < 1.0:
            raise ValueError("MixtureEstimator needs estimators, and switch in [0, 1)")
        self._trust = array("d", [1.0 / count] * count if prior is None else prior)
        if len(self._trust) != count:
            raise ValueError("prior must give every estimator a weight")
        self._evidence = array("d", [0.0]) * count
        self._scratch = None
        self._switch = switch

    @property
    def trust(self) -> tuple:
        """How likely each estimator is to be the right one."""
        return tuple(self._trust)

    def predict(self, action=None, dt: float = 1.0) -> None:
        if self._switch and len(self._trust) > 1:
            _cpu_backend().switch_trust(self._trust, self._switch)
        for estimator in self.estimators:
            estimator.predict(action, dt)

    def correct(self, observation) -> float:
        if len(self.estimators) != len(self._trust):
            raise ValueError("each estimator needs a trust weight")
        for index, estimator in enumerate(self.estimators):
            self._evidence[index] = estimator.correct(observation)
        found = _cpu_backend().combine_evidence(self._trust, self._evidence)
        self._trust, self._evidence = self._evidence, self._trust
        return found

    def combine_into(self, likelihoods: array, scores: array, *, block: int | None = None) -> None:
        """Update trust from member-major log likelihoods without advancing members.

        Each consecutive block holds one row per member, with block steps
        per row. By default the entire sequence is one block.
        Each step includes switching. On failure trust stays unchanged and
        scores may contain a partial result.
        """
        width = self._validate_batch(likelihoods, scores, block)
        if scores:
            self._combine(_cpu_backend().combine_sequence, likelihoods, scores, width)

    def prepare_combination(self, likelihoods: array, scores: array, *, block: int | None = None):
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

    def _validate_batch(self, likelihoods, scores, block):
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

    def _combine(self, kernel, rows, output, width):
        if len(self.estimators) != len(self._trust):
            raise ValueError("each estimator needs a trust weight")
        if not kernel(self._trust, self._switch, rows, self._scratch, output, width, self._evidence):
            raise ValueError("mixture evidence could not be normalized")
        self._trust, self._evidence = self._evidence, self._trust

    def belief(self) -> Belief:
        """The estimators' beliefs, averaged by trust. Where they differ, that adds to the variance."""
        beliefs = [estimator.belief() for estimator in self.estimators]

        mean, variance = _pooled([belief.mean for belief in beliefs], [belief.variance for belief in beliefs], self._trust)
        chances, _ = _pooled([belief.probabilities for belief in beliefs], [], self._trust)
        return Belief(mean, variance, chances)

"""Beliefs of any shape, held as weighted guesses of the state."""

from __future__ import annotations

from array import array
from ctypes import byref, c_uint64
from itertools import chain
from random import Random
from struct import iter_unpack
from typing import TYPE_CHECKING, Any

from .._callers import Uncopied
from .._layers import _cpu_backend
from .._library_calls import count, lend, quick
from ._estimators import Belief, Estimator
from ._pooling import pooled
from ._saved import named, room_for, settled

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .._types import FilePath
    from ._estimators import Guess


def _save(states: array[float], weights: array[float], path: FilePath) -> None:
    settled(quick("particle_save")(*lend(states), *lend(weights), named(path)))


def _restored(path: FilePath, guesses: int, size: int) -> tuple[array[float], array[float]]:
    """The states and the weights of a saved cloud, if it has so many guesses of this size."""
    cells, found = room_for("particle", path), c_uint64()
    settled(quick("particle_load")(*lend(cells), byref(found), count(1), named(path)))
    if found.value != guesses or len(cells) != guesses * (size + 1):
        raise ValueError(f"the file holds {found.value} guesses, and these are {guesses} of {size} numbers")
    return cells[guesses:], cells[:guesses]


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

    def save(self, path: FilePath) -> None:
        """Write the guesses and their weights to `path`, replacing the file only once it is complete."""
        _save(self._states, self._weights, path)

    def restore(self, path: FilePath) -> None:
        """Go on from what `save` wrote, with as many guesses as this walk has."""
        states, weights = _restored(path, len(self._weights), 1)
        self._states, self._weights = states, weights


class ParticleFilter(Uncopied, Estimator):
    """A belief of any shape, held as many guesses of the state.

    move(guess, action, dt, random) returns where one guess goes, drawn at
    random, and likelihood(observation, guess) the log likelihood of what was
    seen. Guesses are drawn anew from the likelier ones once only the share
    `renew` of them still counts.
    """

    _own_copy = "copy.deepcopy"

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

    def save(self, path: FilePath) -> None:
        """Write the guesses and their weights to `path`, replacing the file only once it is complete."""
        _save(array("d", chain.from_iterable(self._guesses)), self._weights, path)

    def restore(self, path: FilePath) -> None:
        """Go on from what `save` wrote, with as many guesses as this filter has. What `move` draws next is not saved."""
        size = len(self._guesses[0])
        states, self._weights = _restored(path, len(self._guesses), size)
        self._guesses = list(iter_unpack(f"{size}d", states))

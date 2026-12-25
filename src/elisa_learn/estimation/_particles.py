"""Beliefs of any shape, held as weighted guesses of the state."""

from __future__ import annotations

from array import array
from ctypes import CFUNCTYPE, POINTER, Structure, byref, c_double, c_int32, c_void_p
from itertools import chain
from operator import index
from random import Random
from struct import iter_unpack
from typing import TYPE_CHECKING, Any, Final, NoReturn

from .._callers import Closed, Uncopied
from .._handles import Handle, done
from .._library_calls import choice, lend, measuring, quick, real, whole
from .._listener import Listener
from ._estimators import Belief, Estimator, unasked
from ._saved import named

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .._types import FilePath
    from ._estimators import Guess

_MOVED = CFUNCTYPE(c_int32, c_void_p, c_void_p, c_void_p)
_EXPECTED = CFUNCTYPE(c_int32, c_void_p, c_void_p, POINTER(c_double))


class _GuessModel(Structure):
    """`ElisaLearnGuessModel`."""

    _fields_: Final = [("context", c_void_p), ("moved", _MOVED), ("expected", _EXPECTED)]


class _Draws(Random):
    """Python's ways to draw, from the random numbers that a cloud of the library keeps, for as long as one call on it lasts."""

    def __init__(self, _: int = 0) -> None:
        self._place: int | None = None

    def _state(self) -> Any:  # noqa: ANN401 - what ctypes passes as it is
        if self._place is None:
            raise RuntimeError("these random numbers are the filter's, and only move() may draw from them")
        return whole(self._place)

    def random(self) -> float:
        return measuring("cloud_fraction")(self._state())

    def getrandbits(self, k: int, /) -> int:
        if k < 0:
            raise ValueError("the number of bits must not be negative")
        state = self._state()
        return sum(quick("cloud_bits")(state, choice(min(32, k - first))) % 2**32 << first for first in range(0, k, 32))

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        return mu + measuring("cloud_normal")(self._state()) * sigma

    def _kept(self, *_: object, **__: object) -> NoReturn:
        raise TypeError("the filter keeps these random numbers: give it a seed when you make it, and save() it with them")

    seed = getstate = setstate = _kept  # type: ignore[assignment]  # none of them can be asked for


class _Cloud(Uncopied, Closed):
    """Weighted guesses that the library keeps."""

    _own_copy = "copy.deepcopy"
    _cloud: Handle

    def _open(self, states: array[float], number: int, renew: float, seed: int, refusal: str) -> None:
        seed = abs(index(seed))
        if seed >> 64:
            raise ValueError("a seed has at most 64 bits")
        try:
            self._cloud = Handle("guess_cloud", *lend(states), whole(number), real(renew), whole(seed))
        except ValueError as error:
            raise ValueError(refusal) from error

    @staticmethod
    def _sizes(cloud: Handle) -> tuple[int, int]:
        """How many guesses there are, and how many numbers each has."""
        sizes = array("Q", (0, 0))
        cloud.does("size", *lend(sizes))
        return sizes[0], sizes[1]

    def _read(self) -> tuple[array[float], array[float], int]:
        """The guesses one after another, their weights, and how many numbers a guess has."""
        number, size = self._sizes(self._cloud)
        states, weights = array("d", bytes(8 * number * size)), array("d", bytes(8 * number))
        self._cloud.does("read", *lend(states), *lend(weights))
        return states, weights, size

    def save(self, path: FilePath) -> None:
        """Write the guesses, their weights and what is drawn next to `path`, replacing the file only once it is complete."""
        self._cloud.save(path)

    def restore(self, path: FilePath) -> None:
        """Go on from what `save` wrote, with as many guesses, as if it had never stopped: also with its `renew` and its random numbers.

        A file from before the library kept those has the guesses and their weights alone.
        """
        saved = self._cloud.__deepcopy__({})
        saved.does("resume", named(path))
        (number, size), own = self._sizes(saved), self._sizes(self._cloud)
        if (number, size) != own:
            raise ValueError(f"the file holds {number} guesses of {size} numbers, and these are {own[0]} of {own[1]}")
        self._cloud = saved


class ParticleWalk(_Cloud):
    """Scalar random walks with independent increments and Gaussian observations."""

    def __init__(self, guesses: Iterable[float], *, variance: float, renew: float = 0.5) -> None:
        states, refusal = array("d", guesses), "provide particles, positive finite observation variance and renew in [0, 1]"
        if not 0.0 < variance < float("inf"):
            raise ValueError(refusal)
        self._variance = variance
        self._open(states, len(states), renew, 0, refusal)

    def filter_into(self, increments: array[float], readings: array[float], draws: array[float],
                    scores: array[float]) -> None:
        """Advance one row of increments per reading. NaN readings skip correction.

        Each observed step uses one systematic resampling draw in [0, 1).
        On failure no guess and no weight changes.
        """
        if any(not isinstance(values, array) or values.typecode != "d"
               for values in (increments, readings, draws, scores)):
            raise TypeError("provide double arrays")
        if scores is increments or scores is readings or scores is draws:
            raise ValueError("scores must be separate from inputs")
        self._cloud.does("walk", *lend(increments), *lend(readings), *lend(draws), real(self._variance), *lend(scores),
                         refusal="invalid particle buffer lengths, draw or observation likelihood")

    @property
    def guesses(self) -> tuple[tuple[float, float], ...]:
        """Scalar states paired with their weights, in particle order."""
        states, weights, _ = self._read()
        return tuple(zip(states, weights))


class ParticleFilter(_Cloud, Estimator):
    """A belief of any shape, held as many guesses of the state.

    move(guess, action, dt, random) returns where one guess goes, drawn at
    random, and likelihood(observation, guess) the log likelihood of what was
    seen. Guesses are drawn anew from the likelier ones once only the share
    `renew` of them still counts.
    """

    def __init__(self, guesses: Iterable[Iterable[float]], move: Callable[[Guess, Any, float, Random], Iterable[float]],
                 likelihood: Callable[[Any, Guess], float], *, renew: float = 0.5, seed: int = 0) -> None:
        rows = [tuple(map(float, guess)) for guess in guesses]
        if len(set(map(len, rows))) > 1:
            raise ValueError("every guess must have as many numbers")
        self._move, self._likelihood = move, likelihood
        self._open(array("d", chain.from_iterable(rows)), len(rows), renew, seed, "ParticleFilter needs guesses, and renew in [0, 1]")
        # A guess where the library has it, for a function that is called for each.
        self._numbers = c_double * len(rows[0])

    def _ask(self, name: str, *settings: Any, moved: Callable[..., None], expected: Callable[..., None],  # noqa: ANN401 - for ctypes
             refusal: str) -> None:
        listener = Listener()
        model = _GuessModel(None, _MOVED(listener.heeding(moved)), _EXPECTED(listener.heeding(expected)))
        status = quick(f"guess_cloud_{name}")(self._cloud.number, byref(model), *settings)
        listener.raise_failure()
        done(status, self._cloud.key, refusal)

    def predict(self, action: object = None, dt: float = 1.0) -> None:
        draws, move, numbers = _Draws(), self._move, self._numbers

        def moved(place: int, random: int) -> None:
            draws._place = random
            guess = numbers.from_address(place)
            after = tuple(move(tuple(guess), action, dt, draws))
            if len(after) != len(guess):
                raise ValueError(f"move must return the {len(guess)} numbers of a guess, not {len(after)}")
            guess[:] = after

        try:
            self._ask("predict", moved=moved, expected=unasked, refusal="move must return finite numbers")
        finally:
            draws._place = None

    def correct(self, observation: object) -> float:
        if observation is None:
            return 0.0
        likelihood, numbers, score = self._likelihood, self._numbers, array("d", (0.0,))

        def expected(place: int, found: Any) -> None:  # noqa: ANN401 - a pointer
            found[0] = likelihood(observation, tuple(numbers.from_address(place)))

        self._ask("correct", *lend(score), moved=unasked, expected=expected, refusal="no guess allows this observation")
        return score[0]

    def belief(self) -> Belief:
        size = self._sizes(self._cloud)[1]
        mean, variance = array("d", bytes(8 * size)), array("d", bytes(8 * size))
        self._cloud.does("belief", *lend(mean), *lend(variance))
        return Belief(tuple(mean), tuple(variance))

    @property
    def guesses(self) -> tuple[tuple[Guess, float], ...]:
        """The guesses and their weights."""
        states, weights, size = self._read()
        return tuple(zip(iter_unpack(f"{size}d", states), weights))

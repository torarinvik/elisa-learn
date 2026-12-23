"""Whether something is still being learned."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Final, Literal

from .._credit._buffers import flat
from .._layers import _cpu_backend

_SETTLE = 50
_VERDICTS: Final[tuple[Verdict, Verdict, Verdict]] = ("learn", "preserve", "doubt")

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator

    from typing_extensions import Buffer

    from .._types import Numbers

    Verdict = Literal["learn", "preserve", "doubt"]


class LearningProgress:
    """How fast each kind of error is falling.

    For every key, such as a context or an objective, it keeps a quick
    average of the errors and a slow one. Progress is how far the quick one is
    below the slow one, less what noise alone would account for, so errors
    that only jump about make none. Give it errors on things that were not
    just learned from: those made before learning from them, or on examples
    kept back.
    """

    def __init__(self, *, quick: float = 0.1, slow: float = 0.01, confidence: float = 2.5) -> None:
        if not 0.0 < slow < quick <= 1.0 or confidence < 0.0:
            raise ValueError("LearningProgress needs 0 < slow < quick <= 1 and a confidence of at least zero")
        self._rates, self._confidence = (float(quick), float(slow)), float(confidence)
        self._tracks: dict[Hashable, array[float]] = {}

    def observe(self, errors: float | Numbers, key: Hashable = None) -> float:
        """Take in one error or several in a row, and return the progress."""
        if key not in self._tracks:
            self._tracks[key] = array("d", bytes(40))
        values = array("f", [errors]) if isinstance(errors, (int, float)) else flat(errors)
        _cpu_backend().follow_progress(self._tracks[key], values, *self._rates)
        return self.progress(key)

    def _regulated(self, key: Hashable, low: float, preserve: float, doubt: float, speed: float, share: float) -> float:
        """The share of a step to take next, from the errors taken in so far and the share before."""
        return _cpu_backend().regulated_share(self._tracks[key], *self._rates, self._confidence, _SETTLE,
                                              low, preserve, doubt, speed, share)

    def _regulate_into(self, errors: Numbers, shares: Buffer, key: Hashable, low: float, preserve: float, doubt: float,
                       speed: float, initial: float) -> float | None:
        values = flat(errors, "errors")
        output = memoryview(shares)
        if output.format != "d" or output.readonly or not output.c_contiguous or output.ndim != 1:
            raise ValueError("provide a writable contiguous double buffer")
        if len(output) != len(values):
            raise ValueError("provide one share per error")
        if not values:
            return None
        track = self._tracks.get(key)
        if track is None:
            track = array("d", bytes(40))
        if not _cpu_backend().regulate(track, values, output, *self._rates, self._confidence, _SETTLE,
                                       low, preserve, doubt, speed, initial):
            raise ValueError("invalid progress or plasticity settings")
        self._tracks[key] = track
        return output[-1]

    def progress(self, key: Hashable = None) -> float:
        """How far the error has fallen of late, or zero."""
        track = self._tracks.get(key)
        return 0.0 if track is None else _cpu_backend().progress_made(track, *self._rates, self._confidence)

    def error(self, key: Hashable = None) -> float | None:
        """The error now, or None where there was none yet."""
        track = self._tracks.get(key)
        return None if track is None else track[0]

    def noise(self, key: Hashable = None) -> float:
        """The standard deviation of the errors around their course."""
        track = self._tracks.get(key)
        return 0.0 if track is None else track[2] ** 0.5

    def count(self, key: Hashable = None) -> int:
        track = self._tracks.get(key)
        return 0 if track is None else int(track[3])

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self._tracks)

    def verdict(self, key: Hashable = None, *, low: float, settle: int = _SETTLE) -> Verdict:
        """What the errors call for.

        "learn" while there is progress or too little has been seen to tell,
        "preserve" where the error is at most `low`, and "doubt" where it is
        higher and not falling: it may be noise, or more than the learner can hold.
        """
        track = self._tracks.get(key)
        return "learn" if track is None else _VERDICTS[
            _cpu_backend().progress_verdict(track, *self._rates, self._confidence, low, settle)]

"""Whether something is still being learned."""

from __future__ import annotations

from array import array

from .._layers import _cpu_backend
from .._credit._buffers import flat


class LearningProgress:
    """How fast each kind of error is falling.

    For every key, such as a context or an objective, it keeps a quick
    average of the errors and a slow one. Progress is how far the quick one is
    below the slow one, less what noise alone would account for, so errors
    that only jump about make none. Give it errors on things that were not
    just learned from: those made before learning from them, or on examples
    kept back.
    """

    def __init__(self, *, quick: float = 0.1, slow: float = 0.01, confidence: float = 2.5):
        if not 0.0 < slow < quick <= 1.0 or confidence < 0.0:
            raise ValueError("LearningProgress needs 0 < slow < quick <= 1 and a confidence of at least zero")
        self._rates, self._confidence = (float(quick), float(slow)), float(confidence)
        self._tracks: dict = {}

    def observe(self, errors, key=None) -> float:
        """Take in one error or several in a row, and return the progress."""
        if key not in self._tracks:
            self._tracks[key] = array("d", bytes(40))
        values = array("f", [errors]) if isinstance(errors, (int, float)) else flat(errors)
        _cpu_backend().follow_progress(self._tracks[key], values, *self._rates)
        return self.progress(key)

    def progress(self, key=None) -> float:
        """How far the error has fallen of late, or zero."""
        track = self._tracks.get(key)
        return 0.0 if track is None else _cpu_backend().progress_made(track, *self._rates, self._confidence)

    def error(self, key=None) -> float | None:
        """The error now, or None where there was none yet."""
        track = self._tracks.get(key)
        return None if track is None else track[0]

    def noise(self, key=None) -> float:
        """The standard deviation of the errors around their course."""
        track = self._tracks.get(key)
        return 0.0 if track is None else track[2] ** 0.5

    def count(self, key=None) -> int:
        track = self._tracks.get(key)
        return 0 if track is None else int(track[3])

    def __iter__(self):
        return iter(self._tracks)

    def verdict(self, key=None, *, low: float, settle: int = 50) -> str:
        """What the errors call for.

        "learn" while there is progress or too little has been seen to tell,
        "preserve" where the error is at most `low`, and "doubt" where it is
        higher and not falling: it may be noise, or more than the learner can hold.
        """
        if self.progress(key) > 0.0 or self.count(key) < settle:
            return "learn"
        return "preserve" if self.error(key) <= low else "doubt"

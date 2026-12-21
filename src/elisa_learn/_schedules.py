"""Learning-rate schedules for `fit`: each maps the pass number, from zero, to that pass's eta.

A schedule with an `observe(loss)` method also hears each pass's loss.
"""
from math import cos, pi
from operator import index

from ._workflow import _min_delta


def _positive(value, name):
    if not value > 0:
        raise ValueError(f"{name} must be positive")
    return value


def step_decay(eta, factor, every):
    """eta, multiplied by factor after every `every` passes."""
    every = index(every)
    _positive(every, "every")
    return lambda epoch: eta * factor ** (epoch // every)


def exponential_decay(eta, factor):
    """eta, multiplied by factor after each pass."""
    return lambda epoch: eta * factor ** epoch


def cosine_decay(eta, epochs, floor=0.0):
    """eta falling along half a cosine to floor at pass `epochs`, and floor after it."""
    epochs = index(epochs)
    _positive(epochs, "epochs")
    return lambda epoch: floor + (eta - floor) * (1 + cos(pi * min(epoch, epochs) / epochs)) / 2


def linear_decay(eta, epochs, floor=0.0):
    """eta falling in a straight line to floor at pass `epochs`, and floor after it."""
    epochs = index(epochs)
    _positive(epochs, "epochs")
    return lambda epoch: floor + (eta - floor) * (1 - min(epoch, epochs) / epochs)


def cosine_restarts(eta, period, floor=0.0, growth=1):
    """`cosine_decay` over `period` passes, starting again from eta each time it reaches floor.

    Each cycle lasts `growth` times as many passes as the one before it.
    """
    period, growth = index(period), index(growth)
    _positive(period, "period")
    _positive(growth, "growth")

    def rate(epoch):
        length, start = period, 0
        while epoch >= start + length:
            start, length = start + length, length * growth
        return floor + (eta - floor) * (1 + cos(pi * (epoch - start) / length)) / 2
    return rate


class _Warmup:
    __slots__ = ("_schedule", "_epochs")

    def __init__(self, schedule, epochs):
        self._schedule = schedule
        self._epochs = epochs

    def __call__(self, epoch):
        return self._schedule(epoch) * min(1.0, (epoch + 1) / self._epochs)

    @property
    def observe(self):
        return self._schedule.observe


def warmup(schedule, epochs):
    """Scale up over the first `epochs` passes and preserve schedule feedback."""
    epochs = index(epochs)
    _positive(epochs, "epochs")
    return _Warmup(schedule, epochs)


class PlateauSchedule:
    """eta, multiplied by factor whenever the observed loss stops improving for `patience` passes.

    `fit` calls observe(loss) after each pass with the validation loss
    when it has validation data, and the training loss otherwise. The
    schedule keeps what it has seen, so each fit takes a new one.
    """

    def __init__(self, eta, factor, patience, floor, min_delta):
        self.eta, self.factor, self.patience, self.floor, self.min_delta = eta, factor, patience, floor, min_delta
        self.best, self.waited = None, 0

    def __repr__(self):
        return (f"PlateauSchedule(eta={self.eta!r}, factor={self.factor!r}, patience={self.patience}, "
                f"floor={self.floor!r}, min_delta={self.min_delta!r})")

    def __call__(self, epoch):
        return self.eta

    def observe(self, loss):
        """Count a pass without improvement, and lower eta once `patience` of them follow each other."""
        if self.best is None or loss < self.best - self.min_delta:
            self.best, self.waited = loss, 0
            return
        self.waited += 1
        if self.waited >= self.patience:
            self.eta, self.waited = max(self.eta * self.factor, self.floor), 0


def reduce_on_plateau(eta, factor=0.5, patience=3, *, floor=0.0, min_delta=0.0):
    """A schedule that starts at eta and multiplies it by factor after `patience` passes without improvement.

    A pass improves when its loss falls more than min_delta below the
    best so far. min_delta must be finite and nonnegative. eta never
    falls below floor.
    """
    patience = index(patience)
    _positive(patience, "patience")
    if not 0 < factor < 1:
        raise ValueError("factor must lie between 0 and 1")
    if floor < 0:
        raise ValueError("floor must not be negative")
    return PlateauSchedule(eta, factor, patience, floor, _min_delta(min_delta))

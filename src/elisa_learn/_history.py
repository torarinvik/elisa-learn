"""The losses and scores of a fit, pass by pass, and what `fit` decides from them."""

from __future__ import annotations

from math import inf, isfinite
from operator import index
from typing import TYPE_CHECKING, Any, SupportsIndex, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

    from .networks._dense_network import Fitted

# What a pass's loss is: one number, or one for each network of a population.
Loss = TypeVar("Loss")


class FitHistory(list[Loss]):
    """Each pass's mean training loss, in order, as `fit` returns it.

    `validation` holds each pass's validation loss when `fit` had
    validation data, `scores` each pass's score when `fit` had a score,
    `best_epoch` the pass with the highest score, or else the lowest
    validation loss, or None, and `seconds` how long each pass took,
    validation and score included.
    """

    def __init__(self) -> None:
        super().__init__()
        self.validation: list[Loss] = []
        self.scores: list[Loss] = []
        self.best_epoch: int | None = None
        self.seconds: list[float] = []


def _fit_history(fitted: Fitted[Loss]) -> FitHistory[Loss]:
    """The FitHistory of the passes the library took."""
    history: FitHistory[Loss] = FitHistory()
    history.extend(fitted.losses)
    history.validation, history.seconds = list(fitted.validation), list(fitted.seconds)
    history.best_epoch, history.scores = fitted.best_epoch, list(fitted.scores)
    return history


def _waited(history: FitHistory[Any]) -> int:
    """How many passes have gone by since the best one."""
    return len(history) - (0 if history.best_epoch is None else history.best_epoch + 1)


def _progress(epoch: int, epochs: int, history: FitHistory[float]) -> str:
    """One line with a pass's training loss, its validation loss and score when `fit` has them, and its time."""
    line = f"epoch {epoch + 1}/{epochs}: loss {history[-1]:.6g}"
    line += f", validation {history.validation[-1]:.6g}" if history.validation else ""
    line += f", score {history.scores[-1]:.6g}" if history.scores else ""
    return line + f", {history.seconds[-1]:.3g} s"


def _sets_best(history: FitHistory[Loss], mean: Callable[[Loss], float], min_delta: float = 0.0) -> bool:
    """Whether the latest pass is a new best: the first, or one that beats the best pass by more than `min_delta`.

    A pass is better for a higher score where `fit` has one, else for a
    lower validation loss. `mean` turns one pass's entry into one number,
    so a population's entries, one number per network, compare by their
    mean.
    """
    entries, sign = (history.scores, 1.0) if history.scores else (history.validation, -1.0)
    best = -inf if history.best_epoch is None else sign * mean(entries[history.best_epoch]) + min_delta
    return sign * mean(entries[-1]) > best


def _min_delta(min_delta: float) -> float:
    """min_delta as a float, checked to be finite and not negative."""
    min_delta = float(min_delta)
    if not isfinite(min_delta) or min_delta < 0.0:
        raise ValueError("min_delta must be finite and not negative")
    return min_delta


def _patience(patience: SupportsIndex | None) -> int | None:
    """patience as a whole number of at least one, or None for no end to it."""
    if patience is None:
        return None
    patience = index(patience)
    if patience < 1:
        raise ValueError("patience must be at least 1")
    return patience

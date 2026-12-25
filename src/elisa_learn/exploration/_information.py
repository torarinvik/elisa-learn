"""How much an action is expected to tell."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .._layers import _cpu_backend
from .._library_calls import lend, quick
from ..estimation._saved import settled

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    # For each action and each situation, the probability of everything that may come of it.
    Chances = Sequence[Sequence[Sequence[float]]]


def _chances(chances: Chances, situations: int) -> tuple[array[float], int]:
    outcomes = len(chances[0][0]) if chances and chances[0] else 0
    flat = array("d", (float(chance) for action in chances for row in action for chance in row))
    if not outcomes or len(flat) != len(chances) * situations * outcomes:
        raise ValueError("chances give, for each action and situation, the probability of every outcome")
    return flat, outcomes


def expected_information(belief: Iterable[float], chances: Chances) -> list[float]:
    """How many nats less undecided each action is expected to leave one about the situation.

    belief holds each situation's probability, and chances[action][situation]
    the probability of every outcome. An outcome that is as random whatever
    the situation tells nothing, however undecided it is itself.
    """
    belief = array("d", belief)
    flat, outcomes = _chances(chances, len(belief))
    gains = array("d", bytes(8 * len(chances)))
    if not _cpu_backend().expected_information(belief, flat, outcomes, gains):
        raise ValueError("belief must give every situation a probability")
    return gains.tolist()


def plan_information(belief: Iterable[float], chances: Chances, *, steps: int,
                     transitions: Iterable[Iterable[Iterable[float]]] | None = None) -> list[float]:
    """How much the best plan that starts with each action is expected to tell in `steps` actions.

    Each later action is chosen knowing what the ones before it showed.
    transitions[action][situation], if given, holds the probabilities of the
    situations the action leads to; otherwise the situation stays as it is.
    """
    belief = array("d", belief)
    flat, outcomes = _chances(chances, len(belief))
    moves = array("d", (float(chance) for action in transitions or () for row in action for chance in row))
    gains = array("d", bytes(8 * len(chances)))
    if not _cpu_backend().foreseen_information(belief, flat, moves, outcomes, int(steps), gains):
        raise ValueError("belief and transitions must fit the situations, and steps be positive")
    return gains.tolist()


def gaussian_information(variance: Iterable[float], noise: Iterable[float]) -> float:
    """How much seeing normally distributed numbers is expected to tell of what lies behind them, in nats.

    variance is how unsure each number is for want of knowing better, such as
    how far several models disagree on it, and noise how much it varies anyway.
    """
    information = array("d", (0.0,))
    settled(quick("normal_information")(*lend(array("d", variance)), *lend(array("d", noise)), *lend(information)),
            "every number needs a variance from 0 up and noise above 0")
    return information[0]

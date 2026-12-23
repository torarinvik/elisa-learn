"""Small labelled point sets for trying out a network: two interleaved moons and spiral arms."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING, SupportsIndex

from ._library_samples import call, generator_state, rows_of, zeros

if TYPE_CHECKING:
    from .._types import Seed


def _count(count: SupportsIndex) -> int:
    count = index(count)
    if count < 1:
        raise ValueError("count must be at least 1")
    return count


def _noise(noise: float) -> float:
    if not noise >= 0:
        raise ValueError("noise must not be negative")
    return noise


def two_moons(count: SupportsIndex, *, noise: float = 0.1, seed: Seed = 0) -> tuple[list[list[float]], list[int]]:
    """`count` points on two interleaved half circles, with labels 0 and 1 taking turns.

    Label 0 lies on the upper half of the unit circle and label 1 on a
    lower half circle shifted right and up, so neither class can be split
    from the other by a straight line. Each coordinate gains Gaussian noise
    of standard deviation `noise`. Returns (samples, labels).
    """
    count, noise = _count(count), _noise(noise)
    points = zeros("d", 2 * count)
    call("draw_moons", generator_state(seed), noise, points)
    return rows_of(points, 2), [position % 2 for position in range(count)]


def spirals(count: SupportsIndex, classes: SupportsIndex = 3, *, turns: float = 1.5, noise: float = 0.05,
            seed: Seed = 0) -> tuple[list[list[float]], list[int]]:
    """`count` points on `classes` spiral arms around the origin, the labels taking turns.

    Each arm winds `turns` times outward from the origin to radius 1, the
    arms evenly spaced in angle. Each coordinate gains Gaussian noise of
    standard deviation `noise`. Returns (samples, labels).
    """
    count, noise = _count(count), _noise(noise)
    classes = index(classes)
    if classes < 2:
        raise ValueError("classes must be at least 2")
    if not turns > 0:
        raise ValueError("turns must be positive")
    points = zeros("d", 2 * count)
    call("draw_spirals", generator_state(seed), classes, turns, noise, points)
    return rows_of(points, 2), [position % classes for position in range(count)]

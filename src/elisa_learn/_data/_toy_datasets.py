"""Small labelled point sets for trying out a network: two interleaved moons and spiral arms."""
from math import cos, pi, sin
from operator import index
from random import Random


def _count(count):
    count = index(count)
    if count < 1:
        raise ValueError("count must be at least 1")
    return count


def _noise(noise):
    if not noise >= 0:
        raise ValueError("noise must not be negative")
    return noise


def two_moons(count, *, noise=0.1, seed=0):
    """`count` points on two interleaved half circles, with labels 0 and 1 taking turns.

    Label 0 lies on the upper half of the unit circle and label 1 on a
    lower half circle shifted right and up, so neither class can be split
    from the other by a straight line. Each coordinate gains Gaussian noise
    of standard deviation `noise`. Returns (samples, labels).
    """
    count, noise, generator = _count(count), _noise(noise), Random(seed)
    samples, labels = [], []
    for position in range(count):
        label, angle = position % 2, generator.uniform(0., pi)
        x, y = (cos(angle), sin(angle)) if label == 0 else (1. - cos(angle), .5 - sin(angle))
        samples.append([x + generator.gauss(0., noise), y + generator.gauss(0., noise)])
        labels.append(label)
    return samples, labels


def spirals(count, classes=3, *, turns=1.5, noise=0.05, seed=0):
    """`count` points on `classes` spiral arms around the origin, the labels taking turns.

    Each arm winds `turns` times outward from the origin to radius 1, the
    arms evenly spaced in angle. Each coordinate gains Gaussian noise of
    standard deviation `noise`. Returns (samples, labels).
    """
    count, noise, generator = _count(count), _noise(noise), Random(seed)
    classes = index(classes)
    if classes < 2:
        raise ValueError("classes must be at least 2")
    if not turns > 0:
        raise ValueError("turns must be positive")
    samples, labels = [], []
    for position in range(count):
        label, radius = position % classes, generator.uniform(0., 1.)
        angle = 2 * pi * (label / classes + turns * radius)
        samples.append([radius * cos(angle) + generator.gauss(0., noise),
                        radius * sin(angle) + generator.gauss(0., noise)])
        labels.append(label)
    return samples, labels

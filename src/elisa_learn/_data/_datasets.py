"""Turning a dataset of separate samples into the frames a network trains on, and reading results back.

The library does the arithmetic, in `src/samples`.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from itertools import chain
from operator import index
from typing import TYPE_CHECKING, SupportsIndex, TypeVar

from ._library_samples import call, flattened, generator_state, rows_of, zeros

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._types import RateFrames, Seed

    Sample = TypeVar("Sample")
    Label = TypeVar("Label")
    # The samples and the labels to train on, and those held out.
    Parts = tuple[list[Sample], list[Label], list[Sample], list[Label]]


def _rows(samples: Iterable[Iterable[float]], name: str) -> list[list[float]]:
    rows = [list(row) for row in samples]
    if not rows:
        raise ValueError(f"{name} must hold at least one sample")
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError(f"every sample in {name} must have the same, positive width")
    return rows


def _positive(value: SupportsIndex, name: str) -> int:
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


def present(samples: Iterable[Iterable[float]], batch: SupportsIndex, steps: SupportsIndex, *,
            drop_last: bool = False) -> memoryview[float]:
    """Frames that hold each batch of samples for `steps` steps, shaped (frames, batch, width).

    The samples fill the batch's rows in order, one batch after another. A
    last batch with fewer samples than rows is filled from the start of the
    samples again, or left out with drop_last=True.
    """
    rows = _rows(samples, "samples")
    batch, steps = _positive(batch, "batch"), _positive(steps, "steps")
    rounds = len(rows) // batch if drop_last else -(-len(rows) // batch)
    if rounds == 0:
        raise ValueError("drop_last leaves no batch: there are fewer samples than rows in a batch")
    width = len(rows[0])
    values = zeros("f", rounds * steps * batch * width)
    call("samples_present", flattened("f", rows), width, batch, steps, values)
    return memoryview(values).cast("B").cast("f", (rounds * steps, batch, width))


def sequence_batches(sequences: Iterable[Iterable[float | Iterable[float]]], batch: SupportsIndex, *,
                     drop_last: bool = False) -> list[memoryview[float]]:
    """Sequences of equal length as frames, one (steps, batch, width) buffer per batch.

    Each sequence is a list of steps, and each step a number or a list of
    numbers. Row r of a batch carries sequence r of that batch through every
    step. A last batch with fewer sequences than rows is filled from the
    first sequences again, or left out with drop_last=True.
    """
    tracks = [[[float(item) for item in value] if isinstance(value, Iterable) else [float(value)]
               for value in sequence] for sequence in sequences]
    if not tracks or not tracks[0] or not tracks[0][0]:
        raise ValueError("sequences must hold at least one sequence of at least one non-empty step")
    steps, width = len(tracks[0]), len(tracks[0][0])
    if any(len(track) != steps or any(len(step) != width for step in track) for track in tracks):
        raise ValueError("every sequence must have the same number of steps and the same width")
    batch = _positive(batch, "batch")
    rounds = len(tracks) // batch if drop_last else -(-len(tracks) // batch)
    if rounds == 0:
        raise ValueError("drop_last leaves no batch: there are fewer sequences than rows in a batch")
    values = zeros("f", rounds * steps * batch * width)
    call("samples_side_by_side", flattened("f", (step for track in tracks for step in track)), steps, width, batch, values)
    size = 4 * steps * batch * width
    packed = memoryview(values).cast("B")
    return [packed[first:first + size].cast("f", (steps, batch, width)) for first in range(0, len(packed), size)]


def mean_rates(rates: RateFrames) -> list[list[float]]:
    """Each row's rates averaged over every step of a (steps, batch, width) result such as `predict` returns."""
    if not isinstance(rates, memoryview):
        frames = [[list(row) for row in frame] for frame in rates]
        rows, width = (len(frames[0]), len(frames[0][0])) if frames and frames[0] else (0, 0)
        if any(len(frame) != rows or any(len(row) != width for row in frame) for frame in frames):
            raise ValueError("every step of rates must hold the same number of rows of one width")
        given = flattened("d", (row for frame in frames for row in frame))
    else:
        rows, width = rates.shape[1:]  # type: ignore[index]  # every view has a shape
        packed = rates.cast("B") if rates.c_contiguous else memoryview(rates.tobytes())
        given = array("d", packed.cast(rates.format))  # type: ignore[call-overload]  # a format of FP32 or FP64 numbers
    if not rows or not given and width:
        raise ValueError("rates must hold at least one step of at least one row")
    if not width:
        return [[] for _ in range(rows)]
    means = zeros("d", rows * width)
    call("samples_averages", given, means)
    return rows_of(means, width)


def final_rates(rates: RateFrames, steps: SupportsIndex, count: SupportsIndex | None = None) -> list[list[float]]:
    """Each sample's rates at the last step it was held, in the order `present` took the samples.

    `rates` has the shape `predict` returns. `count` keeps the first that
    many rows, dropping those a last, filled batch repeated.
    """
    steps = _positive(steps, "steps")
    frames = rates if isinstance(rates, memoryview) else list(rates)
    if not len(frames) or len(frames) % steps:
        raise ValueError("rates must hold a whole number of held batches")
    final = frames[steps - 1::steps]
    rows: list[list[float]] = (
        list(chain.from_iterable(final.tolist())) if isinstance(final, memoryview)  # type: ignore[arg-type]  # nested, as the view has three dimensions
        else [list(row) for frame in final for row in frame])
    return rows if count is None else rows[:index(count)]


def _reference(rows: list[list[float]], reference: Iterable[Iterable[float]] | None) -> array[float]:
    """The features of `reference`, the rows themselves when it is None, as one flat array."""
    basis = rows if reference is None else _rows(reference, "reference")
    if len(basis[0]) != len(rows[0]):
        raise ValueError(f"reference has {len(basis[0])} features, samples have {len(rows[0])}")
    return flattened("d", basis)


def _measured(name: str, rows: list[list[float]], reference: Iterable[Iterable[float]] | None,
              *settings: float) -> tuple[array[float], array[float]]:
    """What the library finds in each feature of the reference: two numbers per feature."""
    first, second = zeros("d", len(rows[0])), zeros("d", len(rows[0]))
    call(name, _reference(rows, reference), *settings, first, second)
    return first, second


def standardize(samples: Iterable[Iterable[float]],
                reference: Iterable[Iterable[float]] | None = None) -> list[list[float]]:
    """Each feature of the samples less its mean and divided by its standard deviation over `reference`.

    reference defaults to the samples themselves. Pass the training samples
    to scale held-out samples as the training samples were. A feature that
    does not vary across reference is only shifted.
    """
    rows = _rows(samples, "samples")
    means, deviations = _measured("samples_moments", rows, reference, 2.0)
    values = flattened("d", rows)
    call("samples_scale", values, means, deviations)
    return rows_of(values, len(means))


def unstandardize(samples: Iterable[Iterable[float]], reference: Iterable[Iterable[float]]) -> list[list[float]]:
    """Undo `standardize(..., reference)`: each feature times its standard deviation over reference, plus its mean.

    A network trained on standardized targets predicts in their scaled
    units; pass its rates and the unscaled training targets to read them in
    the targets' own units.
    """
    rows = _rows(samples, "samples")
    means, deviations = _measured("samples_moments", rows, reference, 2.0)
    values = flattened("d", rows)
    call("samples_unscale", values, means, deviations)
    return rows_of(values, len(means))


def rescale(samples: Iterable[Iterable[float]], reference: Iterable[Iterable[float]] | None = None, *, low: float = 0.0,
            high: float = 1.0) -> list[list[float]]:
    """Each feature mapped linearly so its smallest value over `reference` becomes `low` and its largest `high`.

    reference defaults to the samples themselves; samples outside its range
    land outside [low, high]. A feature that does not vary across reference
    is only shifted, its value becoming low.
    """
    if not low < high:
        raise ValueError("low must be less than high")
    rows = _rows(samples, "samples")
    lowest, scales = _measured("samples_between", rows, reference, low, high)
    values, width = flattened("d", rows), len(scales)
    call("samples_scale", values, lowest, scales)
    call("samples_unscale", values, array("d", [low]) * width, array("d", [1.0]) * width)
    return rows_of(values, width)


def _order(labels: Sequence[object], seed: Seed, stratify: bool) -> list[int]:
    """Every position in a shuffled order; with stratify, each class spread evenly through it."""
    order = zeros("Q", len(labels))
    call("draw_order", generator_state(seed), order)
    if stratify:
        try:
            numbers = {label: number for number, label in enumerate(dict.fromkeys(labels))}
        except TypeError:
            raise TypeError("stratify needs hashable labels, such as class numbers") from None
        call("stratify", order, array("Q", [numbers[label] for label in labels]), len(numbers))
    return order.tolist()


def _parted(samples: list[Sample], labels: list[Label], kept: list[int], taken: list[int]) -> Parts[Sample, Label]:
    """The samples and labels to train on and those held out."""
    return ([samples[position] for position in kept], [labels[position] for position in kept],
            [samples[position] for position in taken], [labels[position] for position in taken])


def split(samples: Iterable[Sample], labels: Iterable[Label], fraction: float, *, seed: Seed = 0,
          stratify: bool = False) -> Parts[Sample, Label]:
    """Shuffled (train_samples, train_labels, held_samples, held_labels) with `fraction` of the samples held out.

    The order comes from `random.Random(seed)`, so a split repeats. At
    least one sample lands on each side. stratify=True holds out each class
    in proportion, to within one sample.
    """
    samples, labels = list(samples), list(labels)
    if len(samples) != len(labels):
        raise ValueError(f"expected {len(samples)} labels, received {len(labels)}")
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie strictly between 0 and 1")
    held = min(max(round(len(samples) * fraction), 1), len(samples) - 1)
    if held < 1:
        raise ValueError("split needs at least two samples")
    order = _order(labels, seed, stratify)
    return _parted(samples, labels, order[held:], order[:held])


def folds(samples: Iterable[Sample], labels: Iterable[Label], count: SupportsIndex, *, seed: Seed = 0,
          stratify: bool = False) -> list[Parts[Sample, Label]]:
    """`count` shuffled (train_samples, train_labels, held_samples, held_labels) splits for cross-validation.

    Every sample is held out in exactly one split. The order comes from
    `random.Random(seed)`, and the held-out parts differ in size by at
    most one sample. stratify=True gives each part every class in
    proportion, to within one sample.
    """
    samples, labels = list(samples), list(labels)
    if len(samples) != len(labels):
        raise ValueError(f"expected {len(samples)} labels, received {len(labels)}")
    count = index(count)
    if not 2 <= count <= len(samples):
        raise ValueError(f"count must lie between 2 and the {len(samples)} samples")
    order = _order(labels, seed, stratify)
    starts = zeros("Q", count + 1)
    call("samples_part_starts", len(order), starts)
    return [_parted(samples, labels, order[:first] + order[last:], order[first:last]) for first, last in zip(starts, starts[1:])]

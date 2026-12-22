"""Turning a dataset of separate samples into the frames a network trains on, and reading results back.

The library does the arithmetic, in `src/samples`.
"""
from array import array
from operator import index

from ._library_samples import call, flattened, generator_state, rows_of, zeros


def _rows(samples, name):
    rows = [list(row) for row in samples]
    if not rows:
        raise ValueError(f"{name} must hold at least one sample")
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError(f"every sample in {name} must have the same, positive width")
    return rows


def _positive(value, name):
    value = index(value)
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


def present(samples, batch, steps, *, drop_last=False):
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


def sequence_batches(sequences, batch, *, drop_last=False):
    """Sequences of equal length as frames, one (steps, batch, width) buffer per batch.

    Each sequence is a list of steps, and each step a number or a list of
    numbers. Row r of a batch carries sequence r of that batch through every
    step. A last batch with fewer sequences than rows is filled from the
    first sequences again, or left out with drop_last=True.
    """
    tracks = [[[float(value)] if not hasattr(value, "__iter__") else [float(item) for item in value]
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


def mean_rates(rates):
    """Each row's rates averaged over every step of a (steps, batch, width) result such as `predict` returns."""
    if not isinstance(rates, memoryview):
        frames = [[list(row) for row in frame] for frame in rates]
        rows, width = (len(frames[0]), len(frames[0][0])) if frames and frames[0] else (0, 0)
        if any(len(frame) != rows or any(len(row) != width for row in frame) for frame in frames):
            raise ValueError("every step of rates must hold the same number of rows of one width")
        given = flattened("d", (row for frame in frames for row in frame))
    else:
        rows, width = rates.shape[1:]
        given = array("d", rates.cast("B").cast(rates.format) if rates.c_contiguous else memoryview(rates.tobytes()).cast(
            rates.format))
    if not rows or not given and width:
        raise ValueError("rates must hold at least one step of at least one row")
    if not width:
        return [[] for _ in range(rows)]
    means = zeros("d", rows * width)
    call("samples_averages", given, means)
    return rows_of(means, width)


def final_rates(rates, steps, count=None):
    """Each sample's rates at the last step it was held, in the order `present` took the samples.

    `rates` has the shape `predict` returns. `count` keeps the first that
    many rows, dropping those a last, filled batch repeated.
    """
    steps = _positive(steps, "steps")
    frames = rates.tolist() if isinstance(rates, memoryview) else [[list(row) for row in frame] for frame in rates]
    if not frames or len(frames) % steps:
        raise ValueError("rates must hold a whole number of held batches")
    rows = [row for last in range(steps - 1, len(frames), steps) for row in frames[last]]
    return rows if count is None else rows[:index(count)]


def _reference(rows, reference):
    """The features of `reference`, the rows themselves when it is None, as one flat array."""
    basis = rows if reference is None else _rows(reference, "reference")
    if len(basis[0]) != len(rows[0]):
        raise ValueError(f"reference has {len(basis[0])} features, samples have {len(rows[0])}")
    return flattened("d", basis)


def _measured(name, rows, reference, *settings):
    """What the library finds in each feature of the reference: two numbers per feature."""
    first, second = zeros("d", len(rows[0])), zeros("d", len(rows[0]))
    call(name, _reference(rows, reference), *settings, first, second)
    return first, second


def standardize(samples, reference=None):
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


def unstandardize(samples, reference):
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


def rescale(samples, reference=None, *, low=0.0, high=1.0):
    """Each feature mapped linearly so its smallest value over `reference` becomes `low` and its largest `high`.

    reference defaults to the samples themselves; samples outside its range
    land outside [low, high]. A feature that does not vary across reference
    is only shifted, its value becoming low.
    """
    if not low < high:
        raise ValueError("low must be less than high")
    rows = _rows(samples, "samples")
    lowest, spans = _measured("samples_ranges", rows, reference)
    values, width = flattened("d", rows), len(spans)
    call("samples_scale", values, lowest, array("d", [span / (high - low) or 1.0 for span in spans]))
    call("samples_unscale", values, array("d", [low]) * width, array("d", [1.0]) * width)
    return rows_of(values, width)


def _order(labels, seed, stratify):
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


def split(samples, labels, fraction, *, seed=0, stratify=False):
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
    kept, taken = order[held:], order[:held]
    return ([samples[position] for position in kept], [labels[position] for position in kept],
            [samples[position] for position in taken], [labels[position] for position in taken])


def folds(samples, labels, count, *, seed=0, stratify=False):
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
    bounds = [len(order) * part // count for part in range(count + 1)]
    splits = []
    for first, last in zip(bounds, bounds[1:]):
        kept, taken = order[:first] + order[last:], order[first:last]
        splits.append(([samples[position] for position in kept], [labels[position] for position in kept],
                       [samples[position] for position in taken], [labels[position] for position in taken]))
    return splits

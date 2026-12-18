"""Turning a dataset of separate samples into the frames a network trains on, and reading results back."""
from array import array
from math import fsum, sqrt
from operator import index
from random import Random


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
    values = array("f")
    for round_number in range(rounds):
        frame = array("f", (value for row in range(batch)
                            for value in rows[(round_number * batch + row) % len(rows)]))
        values.extend(frame * steps)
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
    batches = []
    for round_number in range(rounds):
        rows = [tracks[(round_number * batch + row) % len(tracks)] for row in range(batch)]
        values = array("f", (value for step in range(steps) for row in rows for value in row[step]))
        batches.append(memoryview(values).cast("B").cast("f", (steps, batch, width)))
    return batches


def mean_rates(rates):
    """Each row's rates averaged over every step of a (steps, batch, width) result such as `predict` returns."""
    frames = rates.tolist() if isinstance(rates, memoryview) else [[list(row) for row in frame] for frame in rates]
    if not frames or not frames[0]:
        raise ValueError("rates must hold at least one step of at least one row")
    return [[fsum(frame[row][column] for frame in frames) / len(frames) for column in range(len(frames[0][row]))]
            for row in range(len(frames[0]))]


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


def _reference_columns(rows, reference):
    """The features of `reference`, the rows themselves when it is None, one tuple per feature."""
    basis = rows if reference is None else _rows(reference, "reference")
    if len(basis[0]) != len(rows[0]):
        raise ValueError(f"reference has {len(basis[0])} features, samples have {len(rows[0])}")
    return list(zip(*basis))


def _moments(rows, reference):
    """Each feature's mean over reference, and its standard deviation, or 1 where it does not vary."""
    columns = _reference_columns(rows, reference)
    means = [fsum(column) / len(column) for column in columns]
    deviations = [sqrt(fsum((value - mean) ** 2 for value in column) / len(column))
                  for column, mean in zip(columns, means)]
    return means, [deviation if deviation > 0 else 1.0 for deviation in deviations]


def standardize(samples, reference=None):
    """Each feature of the samples less its mean and divided by its standard deviation over `reference`.

    reference defaults to the samples themselves. Pass the training samples
    to scale held-out samples as the training samples were. A feature that
    does not vary across reference is only shifted.
    """
    rows = _rows(samples, "samples")
    means, scales = _moments(rows, reference)
    return [[(value - mean) / scale for value, mean, scale in zip(row, means, scales)] for row in rows]


def unstandardize(samples, reference):
    """Undo `standardize(..., reference)`: each feature times its standard deviation over reference, plus its mean.

    A network trained on standardized targets predicts in their scaled
    units; pass its rates and the unscaled training targets to read them in
    the targets' own units.
    """
    rows = _rows(samples, "samples")
    means, scales = _moments(rows, reference)
    return [[value * scale + mean for value, mean, scale in zip(row, means, scales)] for row in rows]


def rescale(samples, reference=None, *, low=0.0, high=1.0):
    """Each feature mapped linearly so its smallest value over `reference` becomes `low` and its largest `high`.

    reference defaults to the samples themselves; samples outside its range
    land outside [low, high]. A feature that does not vary across reference
    is only shifted, its value becoming low.
    """
    if not low < high:
        raise ValueError("low must be less than high")
    rows = _rows(samples, "samples")
    columns = _reference_columns(rows, reference)
    lowest = [min(column) for column in columns]
    spans = [(max(column) - least) / (high - low) or 1.0 for column, least in zip(columns, lowest)]
    return [[(value - least) / span + low for value, least, span in zip(row, lowest, spans)] for row in rows]


def _order(labels, seed, stratify):
    """Every position in a shuffled order; with stratify, each class spread evenly through it."""
    order = list(range(len(labels)))
    Random(seed).shuffle(order)
    if not stratify:
        return order
    members = {}
    for position in order:
        try:
            members.setdefault(labels[position], []).append(position)
        except TypeError:
            raise TypeError("stratify needs hashable labels, such as class numbers") from None
    # Each class's members take evenly spaced places, so any stretch of the order holds every class in proportion.
    placed = [((rank + .5) / len(group), position) for group in members.values() for rank, position in enumerate(group)]
    return [position for _, position in sorted(placed)]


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

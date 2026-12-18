"""Samples and labels read from delimited text files such as CSV, and labels turned into class numbers."""
import csv
from operator import index


def _label_position(label_column, width):
    """The zero-based column of the labels in rows of `width` columns."""
    try:
        return range(width)[index(label_column)]
    except IndexError:
        raise ValueError(f"label_column {label_column} is outside rows of {width} columns") from None


def _parsed_row(number, row, label_position, label_type):
    """One row's sample of floats and its label, with the line number in any error."""
    try:
        sample = [float(field) for position, field in enumerate(row) if position != label_position]
    except ValueError as error:
        raise ValueError(f"line {number}: {error}") from None
    if label_position is None:
        return sample, None
    try:
        return sample, label_type(row[label_position].strip())
    except ValueError as error:
        raise ValueError(f"line {number}: label {row[label_position]!r}: {error}") from None


def read_csv(path, *, label_column=-1, label_type=str, header=False, delimiter=","):
    """Read a file of numeric features and one label column; return (samples, labels).

    Each row that is not blank gives one sample, the floats of every column
    but the label column, and one label, that column's text passed through
    `label_type`: str keeps it as written, int or float convert it.
    label_column counts from zero, or from the end when negative; None reads
    every column as a feature and returns None for the labels. header=True
    skips the first row. A row whose length differs from the first one's, or
    a field that does not convert, raises ValueError naming its line.
    """
    with open(path, newline="") as file:
        rows = [(number, row) for number, row in enumerate(csv.reader(file, delimiter=delimiter), start=1)
                if any(field.strip() for field in row)]
    rows = rows[1:] if header else rows
    if not rows:
        return [], None if label_column is None else []
    width = len(rows[0][1])
    label_position = None if label_column is None else _label_position(label_column, width)
    if label_position is not None and width < 2:
        raise ValueError("rows need a feature column besides the label column")
    for number, row in rows:
        if len(row) != width:
            raise ValueError(f"line {number}: expected {width} columns, received {len(row)}")
    parsed = [_parsed_row(number, row, label_position, label_type) for number, row in rows]
    samples = [sample for sample, _ in parsed]
    return samples, None if label_position is None else [label for _, label in parsed]


def encode_labels(labels, classes=None):
    """Number each label by its class; return (codes, classes).

    Without `classes`, the classes are the distinct labels in sorted order.
    Pass the classes a training set returned to number another set the same
    way; a label outside them raises ValueError.
    """
    labels = list(labels)
    classes = sorted(set(labels)) if classes is None else list(classes)
    if len(set(classes)) != len(classes):
        raise ValueError("classes must not repeat")
    numbers = {name: number for number, name in enumerate(classes)}
    unknown = [label for label in labels if label not in numbers]
    if unknown:
        raise ValueError(f"label {unknown[0]!r} is not among the classes")
    return [numbers[label] for label in labels], classes

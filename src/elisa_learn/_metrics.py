"""Targets for classification and measures of how well rates match them."""

from __future__ import annotations

from ctypes import c_double, c_int64, c_uint64
from operator import index
from typing import TYPE_CHECKING, SupportsIndex

from ._scored_values import call, integers, one_score, packed, row_labels, score

if TYPE_CHECKING:
    from collections.abc import Iterable
    from ctypes import Array

    from ._scored_values import Values
    from ._types import ClassScore, Labels, Rates


def _rates(rates: Rates) -> Values:
    """Rows of one rate per class, from the last step where there are several."""
    values = packed(rates, "rates")
    if values.dimensions < 2:
        raise ValueError("rates must hold rows of one rate per class")
    return values.last_frame()


def one_hot(labels: Labels, classes: SupportsIndex) -> list[list[float]]:
    """One row per label with 1 at the label's class and 0 elsewhere."""
    classes = index(classes)
    if classes < 1:
        raise ValueError("classes must be positive")
    whole = integers(labels)
    if not len(whole):
        return []
    cells = (c_double * (len(whole) * classes))()
    call("one_hot", whole, len(whole), classes, cells, len(cells), labels=whole, classes=classes)
    return [cells[start:start + classes] for start in range(0, len(cells), classes)]


def predicted_labels(rates: Rates) -> list[int]:
    """Each row's class: the column with the largest rate, the first of equal ones.

    Takes the same shapes as `accuracy`.
    """
    values = _rates(rates)
    labels = (c_int64 * values.rows)()
    score("predict", values, values.width, labels, values.rows)
    return labels[:]


def accuracy(rates: Rates, labels: Labels) -> float:
    """The fraction of rows whose largest rate is at the row's label.

    rates is a (batch, classes) matrix, or a (steps, batch, classes) view
    such as `predict` returns, whose last step is used.
    """
    return top_k_accuracy(rates, labels, 1)


def top_k_accuracy(rates: Rates, labels: Labels, k: SupportsIndex) -> float:
    """The fraction of rows whose label is among the row's `k` largest rates.

    Takes the same shapes as `accuracy`, which is top_k_accuracy with k=1.
    Equal rates rank in class order.
    """
    values, k = _rates(rates), index(k)
    if not 1 <= k <= values.width:
        raise ValueError(f"k must lie between 1 and the {values.width} classes")
    labels = row_labels(values, labels)
    return one_score("top", values, values.width, labels, len(labels), k)


def confusion_matrix(rates: Rates, labels: Labels) -> list[list[int]]:
    """Counts of each label against each predicted class, as rows by label and columns by prediction.

    Takes the same shapes as `accuracy`; the prediction is the class with
    the largest rate.
    """
    counts, classes = _confusion(rates, labels)
    return [counts[start:start + classes] for start in range(0, len(counts), classes)]


def _confusion(rates: Rates, labels: Labels) -> tuple[Array[c_uint64], int]:
    """The counts row after row, and how many classes there are."""
    values = _rates(rates)
    labels, classes = row_labels(values, labels), values.width
    counts = (c_uint64 * (classes * classes))()
    score("confusion", values, classes, labels, len(labels), counts, len(counts), labels=labels)
    return counts, classes


def class_scores(matrix: Iterable[Iterable[SupportsIndex]]) -> list[ClassScore]:
    """Each class's precision, recall, F1 score and support from a `confusion_matrix`.

    Precision is the share of predictions of the class that were right,
    recall the share of the class's samples predicted as it, and support
    how many samples carry the class. A share of nothing counts as 0.
    """
    rows = [[index(count) for count in row] for row in matrix]
    classes = len(rows)
    if not rows or any(len(row) != classes for row in rows):
        raise ValueError("matrix must be a square confusion matrix with at least one class")
    if any(count < 0 for row in rows for count in row):
        raise ValueError("matrix must hold counts, which are not negative")
    counts = (c_uint64 * (classes * classes))(*[count for row in rows for count in row])
    scores, support = (c_double * (3 * classes))(), (c_uint64 * classes)()
    call("class_scores", counts, len(counts), scores, len(scores), support, classes)
    return [{"precision": scores[3 * label], "recall": scores[3 * label + 1], "f1": scores[3 * label + 2],
             "support": support[label]} for label in range(classes)]


def cross_entropy(rates: Rates, labels: Labels, *, floor: float = 1e-12) -> float:
    """The mean negative log of the rate each row gives its label, for softmax outputs.

    Takes the same shapes as `accuracy`. Rates below floor count as floor,
    so a confident mistake costs a large but finite amount.
    """
    values = _rates(rates)
    labels = row_labels(values, labels)
    return one_score("cross_entropy", values, values.width, labels, len(labels), floor, labels=labels)


def balanced_accuracy(rates: Rates, labels: Labels) -> float:
    """The mean over the classes among the labels of the share of each class's rows predicted as it.

    Takes the same shapes as `accuracy`. Every class that occurs counts the
    same however many rows carry it, so always guessing a common class
    scores no better than chance.
    """
    counts, classes = _confusion(rates, labels)
    share = c_double()
    call("balanced_accuracy", counts, len(counts), classes, share, 1)
    return share.value


def roc_auc(rates: Rates, labels: Labels) -> float:
    """The area under the ROC curve: the chance a row of a class outranks a row outside it.

    Takes the same shapes as `accuracy`. With two classes it is the area of
    column 1 for label 1; with more, the mean of each class's area against
    the rest, over the classes with rows both in and outside them. Equal
    rates count half.
    """
    values = _rates(rates)
    labels = row_labels(values, labels)
    if values.width < 2:
        raise ValueError("roc_auc needs at least two classes")
    return one_score("roc_area", values, values.width, labels, len(labels), labels=labels)

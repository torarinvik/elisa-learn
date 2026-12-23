"""Measures of how far predicted values lie from real-valued targets."""

from __future__ import annotations

from array import array
from ctypes import c_double
from typing import TYPE_CHECKING

from ._scored_values import one_score, packed

if TYPE_CHECKING:
    from ctypes import Array

    from ._scored_values import Values
    from ._types import Measurable


def _paired(predictions: Measurable, targets: Measurable) -> tuple[Values, Array[c_double], int]:
    """Predicted rows, the targets as doubles, and their count, as the measures compare them.

    A (steps, batch, width) prediction against a (batch, width) target uses
    its last step, as `predict` output meets a sample's target. Two
    sequences compare frame by frame.
    """
    predicted, expected = packed(predictions, "predictions"), packed(targets, "targets")
    if predicted.dimensions == 3 and expected.dimensions == 2:
        predicted = predicted.last_frame()
    if predicted.rows != expected.rows:
        raise ValueError(f"expected {predicted.rows} target rows, received {expected.rows}")
    if predicted.width != expected.width:
        raise ValueError(f"every prediction and target row must hold {predicted.width} values")
    truths = expected.flat if expected.flat.format == "d" else memoryview(array("d", expected.flat))
    return predicted, (c_double * len(truths)).from_buffer_copy(truths), len(truths)


def mean_squared_error(predictions: Measurable, targets: Measurable) -> float:
    """The mean of the squared differences over every value.

    predictions and targets are matrices of one row per sample. A
    (steps, batch, width) view such as `predict` returns meets a
    (batch, width) target at its last step, and a sequence of the same
    shape frame by frame. A flat list counts as one value per row.
    """
    return one_score("squared_error", *_paired(predictions, targets))


def mean_absolute_error(predictions: Measurable, targets: Measurable) -> float:
    """The mean of the absolute differences over every value, for the shapes `mean_squared_error` takes."""
    return one_score("absolute_error", *_paired(predictions, targets))


def r2_score(predictions: Measurable, targets: Measurable) -> float:
    """The coefficient of determination, averaged over the outputs with equal weight.

    Each output scores 1 minus its squared error over its targets' spread
    around their mean: 1 is a perfect fit, 0 matches always predicting the
    mean, and worse fits go below 0. Takes the shapes `mean_squared_error`
    takes.
    """
    predicted, truths, count = _paired(predictions, targets)
    return one_score("determination", predicted, truths, count, predicted.width)

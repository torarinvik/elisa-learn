"""Least squares of least norm, by a singular value decomposition in Elisa."""

from __future__ import annotations

from array import array
from collections.abc import Sequence

from .._layers import _cpu_backend
from ._estimators import _matrix

# The spacing of FP64 numbers at one.
_PRECISION = 2.220446049250313e-16


def least_squares(design: Sequence[Sequence[float]], targets: Sequence[Sequence[float]], *,
                  cutoff: float | None = None) -> tuple[list[list[float]], int]:
    """The solution of least norm of ``design @ solution ≈ targets``, and the rank found.

    ``design`` and ``targets`` are matrices given by their rows, one row of
    ``targets`` for each row of ``design``. Singular values at or below
    ``cutoff`` times the largest are taken as nought; the default, the spacing
    of FP64 numbers at one times the longer side of the design, is LAPACK's
    and NumPy's. Directions the design does not determine stay at nought. The
    solution is given by its rows, one for each column of the design.
    """
    rows = len(design)
    packed = _matrix(design, "design", height=rows)
    columns = len(packed) // rows
    wanted = _matrix(targets, "targets", height=rows)
    outputs = len(wanted) // rows
    cutoff = _PRECISION * max(rows, columns) if cutoff is None else float(cutoff)
    if not cutoff >= 0.0:
        raise ValueError("cutoff must be a number no less than nought")
    solution = array("d", bytes(8 * columns * outputs))
    work = array("d", bytes(8 * (rows * columns + columns * columns)))
    rank = _cpu_backend().least_squares(packed, wanted, columns, cutoff, solution, work)
    if rank < 0:
        raise ArithmeticError("the rotations of the decomposition did not settle")
    return [list(solution[row * outputs:(row + 1) * outputs]) for row in range(columns)], rank

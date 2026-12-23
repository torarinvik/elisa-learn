"""Samples and labels read from delimited text files such as CSV, and labels turned into class numbers."""

from __future__ import annotations

from array import array
from ctypes import POINTER, Structure, byref, c_double, c_int32, c_int64, c_size_t, c_ubyte, c_uint32, c_uint64
from functools import lru_cache
from operator import index
from typing import Any, Final

from .. import _library_binding
from ._library_samples import rows_of, zeros


class _Format(Structure):
    _fields_ = [("delimiter", c_uint32), ("header", c_uint32), ("labelled", c_uint32), ("label_column", c_int64)]


class _Table(Structure):
    _fields_ = [(name, c_uint64) for name in ("rows", "features", "label_bytes", "row", "columns", "start", "end")]


_TEXT: Final = (POINTER(c_ubyte), c_size_t)
_PLACES: Final = (POINTER(c_uint64), c_size_t)
_SIGNATURES: Final = {
    "measure": (*_TEXT, POINTER(_Format), POINTER(_Table)),
    "read": (*_TEXT, POINTER(_Format), POINTER(_Table), POINTER(c_double), c_size_t, *_PLACES, *_PLACES, *_TEXT),
}
_RAGGED, _NOT_A_NUMBER, _NO_COLUMN = 14, 15, 16


@lru_cache(maxsize=1)
def _functions() -> dict[str, Any]:
    return _library_binding.functions("table_", _SIGNATURES, c_int32)


def _checked(status, table, text, column):
    """Say in which line a table is at fault, and why."""
    line = f"line {table.row}: "
    if status == _RAGGED:
        raise ValueError(f"{line}expected {table.features} columns, received {table.columns}")
    if status == _NOT_A_NUMBER:
        field = text[table.start:table.end].decode(errors="replace")
        raise ValueError(f"{line}could not convert string to float: {field!r}")
    if status == _NO_COLUMN and table.columns < 2 and column in (0, -1):
        raise ValueError("rows need a feature column besides the label column")
    if status == _NO_COLUMN:
        raise ValueError(f"label_column {column} is outside rows of {table.columns} columns")
    if status:
        raise ValueError(_library_binding.explained(status))


def _labels(texts, ends, lines, label_type):
    """What the caller makes of each label's text."""
    names = [str(texts[first:end], "utf-8") for first, end in zip((0, *ends), ends)]
    if label_type is str:
        return names
    labels = []
    for line, name in zip(lines, names):
        try:
            labels.append(label_type(name))
        except ValueError as error:
            raise ValueError(f"line {line}: label {name!r}: {error}") from None
    return labels


def read_csv(path, *, label_column=-1, label_type=str, header=False, delimiter=","):
    """Read a UTF-8 file of numeric features and one label column; return (samples, labels).

    Each row that is not blank gives one sample, the floats of every column
    but the label column, and one label, that column's text passed through
    `label_type`: str keeps it as written, int or float convert it.
    label_column counts from zero, or from the end when negative; None reads
    every column as a feature and returns None for the labels. header=True
    skips the first row. A row whose length differs from the first one's, or
    a field that does not convert, raises ValueError naming its line. The
    delimiter is one ASCII character.
    """
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise TypeError(f"the delimiter must be one character, not {delimiter!r}")
    if not delimiter.isascii() or delimiter in '"\r\n\0':
        raise ValueError("the delimiter must be one ASCII character, and no quote or line end")
    with open(path, "rb") as file:
        text = file.read()
    if not text.isascii():
        # Says where a file is not UTF-8, wherever that is.
        text.decode()
    column = None if label_column is None else index(label_column)
    table, form = _Table(), _Format(ord(delimiter), bool(header), column is not None, column or 0)
    given = (*_library_binding.lent(text, c_ubyte, "B"), byref(form), byref(table))
    _checked(_functions()["measure"](*given), table, text, column)
    samples, lines = zeros("d", table.rows * table.features), zeros("Q", table.rows)
    ends = zeros("Q", 0 if column is None else table.rows)
    texts = array("B", bytes(table.label_bytes))
    rows, features = table.rows, table.features
    _checked(_functions()["read"](*given, *_library_binding.lent(samples, c_double, "d"),
                                  *_library_binding.lent(lines, c_uint64, "Q"), *_library_binding.lent(ends, c_uint64, "Q"),
                                  *_library_binding.lent(texts, c_ubyte, "B")), table, text, column)
    return (rows_of(samples, features) if rows else [],
            None if column is None else _labels(memoryview(texts), ends, lines, label_type))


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

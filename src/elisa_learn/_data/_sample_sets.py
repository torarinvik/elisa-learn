"""Data sets and the scales of their features, which the library keeps."""

from __future__ import annotations

from array import array
from ctypes import byref, c_char_p, c_float
from operator import index
from os import fsencode
from typing import TYPE_CHECKING, Any, SupportsIndex

from .._callers import Closed
from .._handles import Handle, done
from .._library_calls import choice, lend, lend_indices, quick, real, sizing, whole
from ._datasets import _rows
from ._library_samples import flattened, zeros
from ._tables import _delimiter, _Format, encode_labels

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from typing_extensions import Self

    from .._types import FilePath

_UNKNOWN_CLASS, _RAGGED, _NOT_A_NUMBER = 8, 14, 15


def _seeded(seed: SupportsIndex) -> Any:  # noqa: ANN401 - what ctypes passes as it is
    seed = index(seed)
    if not 0 <= seed < 1 << 64:
        raise ValueError("seed must be a whole number of 64 bits")
    return whole(seed)


def _size(value: SupportsIndex, name: str) -> Any:  # noqa: ANN401 - what ctypes passes as it is
    value = index(value)
    if not 0 < value < 1 << 32:
        raise ValueError(f"{name} must be at least 1")
    return whole(value)


def _texts(names: Sequence[str]) -> tuple[array[int], array[int]]:
    """Names one after the other as UTF-8, and where each ends."""
    text, ends = array("B"), array("Q")
    for name in names:
        text.frombytes(name.encode())
        ends.append(len(text))
    return text, ends


class SampleSet(Closed):
    """Samples of equally many features, and a class for each if they have labels.

    The library holds the numbers, reads them from a file, divides them and
    lays them out as frames, so none of that is done number by number in
    Python. Labels are text, and classes are numbered in the order of their
    names. `len()` says how many samples there are.
    """

    def __init__(self, samples: Iterable[Iterable[float]], labels: Iterable[str] | None = None) -> None:
        rows = _rows(samples, "samples")
        codes, names = ([], []) if labels is None else encode_labels(labels)
        if labels is not None and len(codes) != len(rows):
            raise ValueError(f"expected {len(rows)} labels, received {len(codes)}")
        if any(not isinstance(name, str) for name in names):
            raise TypeError("labels must be text")
        text, ends = _texts(names)
        self._hold(Handle("sample_set", *lend(flattened("d", rows)), whole(len(rows[0])), *lend(array("I", codes)),
                          *lend(text), *lend(ends)))

    def _hold(self, handle: Handle) -> None:
        self._handle = handle
        self._values, classes, text, ends = handle.lent("dIBQ")
        self._classes = classes.toreadonly()
        self._width = sizing("sample_set_width")(handle.number)
        self._names = tuple(str(text[first:end], "utf-8") for first, end in zip((0, *ends), ends))

    @classmethod
    def _of(cls, handle: Handle) -> Self:
        made = cls.__new__(cls)
        made._hold(handle)
        return made

    @classmethod
    def read(cls, path: FilePath, *, label_column: SupportsIndex | None = -1, header: bool = False,
             delimiter: str = ",") -> Self:
        """The table in a file, as `read_csv` reads it. A row that is no sample raises ValueError naming its line."""
        column = None if label_column is None else index(label_column)
        form = _Format(_delimiter(delimiter), bool(header), column is not None, column or 0)
        fault, number = zeros("Q", 3), zeros("Q", 1)
        status = quick("sample_set_read")(c_char_p(fsencode(path)), byref(form), *lend(fault), *lend(number))
        line, columns, expected = fault
        if status == _RAGGED:
            raise ValueError(f"line {line}: expected {expected} columns, received {columns}")
        if status == _NOT_A_NUMBER:
            raise ValueError(f"line {line}: a feature is not a number")
        done(status)
        return cls._of(Handle.adopted("sample_set", number[0]))

    @classmethod
    def two_moons(cls, count: SupportsIndex, *, noise: float = 0.1, seed: SupportsIndex = 0) -> Self:
        """Points on two interleaved half circles. The library draws them, so they differ from the function `two_moons`."""
        return cls._of(Handle("sample_set", _size(count, "count"), real(noise), _seeded(seed), how="moons"))

    @classmethod
    def spirals(cls, count: SupportsIndex, classes: SupportsIndex = 3, *, turns: float = 1.5, noise: float = 0.05,
                seed: SupportsIndex = 0) -> Self:
        """Points on arms that wind out from the origin, one for each class. The library draws them."""
        return cls._of(Handle("sample_set", _size(count, "count"), _size(classes, "classes"), real(turns), real(noise),
                              _seeded(seed), how="spirals"))

    @classmethod
    def load(cls, path: FilePath) -> Self:
        """The set that `save` wrote."""
        return cls._of(Handle.load("sample_set", path))

    def save(self, path: FilePath) -> None:
        """Keep the set in a file, which is replaced in one step."""
        self._handle.save(path)

    def __len__(self) -> int:
        return len(self._values) // self.width

    @property
    def width(self) -> int:
        """How many features a sample has."""
        return self._width

    @property
    def names(self) -> tuple[str, ...]:
        """The classes' names, in the order of their numbers. Drawn points have classes named "0", "1" and so on."""
        return self._names

    @property
    def classes(self) -> memoryview[int]:
        """The number of each sample's class, to read. It is empty without labels."""
        return self._classes

    @property
    def values(self) -> memoryview[float]:
        """The features as the library holds them, shaped (samples, width). Writing to them changes the set."""
        return self._values.cast("B").cast("d", (len(self), self.width))

    def _divided(self, name: str, *settings: Any) -> tuple[Self, Self]:  # noqa: ANN401 - what ctypes passes as it is
        places, held = zeros("Q", len(self)), zeros("Q", 1)
        done(quick(name)(self._handle.number, *settings, *lend(places), *lend(held)))
        return self.take(places[held[0]:]), self.take(places[:held[0]])

    def split(self, fraction: float, *, seed: SupportsIndex = 0, stratify: bool = False) -> tuple[Self, Self]:
        """A set to train on and one of `fraction` of the samples to hold out.

        stratify=True holds out each class in proportion, to within one sample.
        """
        return self._divided("sample_set_divide", real(fraction), _seeded(seed), choice(bool(stratify)))

    def fold(self, part: SupportsIndex, count: SupportsIndex, *, seed: SupportsIndex = 0,
             stratify: bool = False) -> tuple[Self, Self]:
        """A set to train on and part `part` of `count` to hold out. With one seed, the parts hold out every sample once."""
        part = index(part)
        if part < 0:
            raise ValueError("part is counted from 0")
        return self._divided("sample_set_fold", whole(part), _size(count, "count"), _seeded(seed), choice(bool(stratify)))

    def take(self, places: Iterable[SupportsIndex]) -> Self:
        """The samples at these places, in a set of their own with all the names."""
        return self._of(Handle("sample_set", self._handle.number, *lend_indices(places), how="take"))

    def numbered_as(self, other: SampleSet) -> Self:
        """The same samples with their classes numbered as those of `other`, which must have them all."""
        unknown, number = zeros("Q", 1), zeros("Q", 1)
        status = quick("sample_set_number_as")(self._handle.number, other._handle.number, *lend(unknown), *lend(number))
        if status == _UNKNOWN_CLASS:
            raise ValueError(f"the class {self.names[self.classes[unknown[0]]]!r} is not in the other set")
        done(status)
        return self._of(Handle.adopted("sample_set", number[0]))

    def _frames(self, name: str, batch: SupportsIndex, steps: SupportsIndex, width: int, *settings: Any,  # noqa: ANN401 - what ctypes passes
                ) -> memoryview[float]:
        rows, held = _size(batch, "batch"), _size(steps, "steps")
        count = sizing("sample_set_frames")(self._handle.number, rows, held)
        values = zeros("f", count * index(batch) * width)
        done(quick(name)(self._handle.number, rows, held, *settings, *lend(values)))
        return memoryview(values).cast("B").cast("f", (count, index(batch), width))

    def inputs(self, batch: SupportsIndex, steps: SupportsIndex) -> memoryview[float]:
        """Frames that hold each batch of samples for `steps` steps, shaped (frames, batch, width), as `present` lays them out."""
        return self._frames("sample_set_inputs", batch, steps, self.width)

    def targets(self, batch: SupportsIndex, steps: SupportsIndex, *, on: float = 1.0, off: float = 0.0) -> memoryview[float]:
        """What a network should answer to `inputs`: `on` for the sample's class and `off` for the others."""
        if not self.names:
            raise ValueError("samples without labels have no targets")
        return self._frames("sample_set_targets", batch, steps, len(self.names), c_float(on), c_float(off))

    def __repr__(self) -> str:
        return f"SampleSet({len(self)} samples, width={self.width}, classes={len(self.names)})"


class SampleScale(Closed):
    """What makes the features of samples alike, found in one set and used on any with as many features.

    `standard` gives every feature of the set the mean 0 and the standard
    deviation 1, and `between` maps its range to `low` and `high`. Find it in
    the training samples and use it on those held out as well.
    """

    def __init__(self) -> None:
        raise TypeError("SampleScale.standard, .between and .load make a scale")

    @classmethod
    def _of(cls, handle: Handle) -> Self:
        made = cls.__new__(cls)
        made._handle = handle
        return made

    @classmethod
    def standard(cls, samples: SampleSet) -> Self:
        """What gives every feature of the samples the mean 0 and the standard deviation 1."""
        return cls._of(Handle("sample_scale", samples._handle.number, how="standard"))

    @classmethod
    def between(cls, samples: SampleSet, low: float = 0.0, high: float = 1.0) -> Self:
        """What maps the least value of every feature to `low` and its greatest to `high`."""
        return cls._of(Handle("sample_scale", samples._handle.number, real(low), real(high), how="between"))

    @classmethod
    def load(cls, path: FilePath) -> Self:
        """The scale that `save` wrote."""
        return cls._of(Handle.load("sample_scale", path))

    def save(self, path: FilePath) -> None:
        """Keep the scale in a file, which is replaced in one step."""
        self._handle.save(path)

    def _changed(self, name: str, samples: SampleSet | array[float]) -> None:
        values = samples._values if isinstance(samples, SampleSet) else samples
        if not isinstance(values, memoryview) and (not isinstance(values, array) or values.typecode != "d"):
            raise TypeError("a scale changes a SampleSet or an array('d') of whole samples")
        done(quick(name)(self._handle.number, *lend(values)))

    def apply(self, samples: SampleSet | array[float]) -> None:
        """Scale the samples where they are."""
        self._changed("sample_scale_apply", samples)

    def undo(self, samples: SampleSet | array[float]) -> None:
        """Bring scaled samples, or what a network answers in their units, back."""
        self._changed("sample_scale_undo", samples)

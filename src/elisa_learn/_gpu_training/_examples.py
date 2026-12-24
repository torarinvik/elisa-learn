"""Training on sequences gathered from examples kept on a GPU.

An example is one sample's sequence: its frames and its targets at every
step. `keep_examples` copies a set of examples to the device once. Each
`train_examples` call then names, sequence by sequence, the examples that
make up each sequence's batch, and the device gathers their frames and
targets itself, so a call sends the device only those numbers. Where the
device takes no part in a call, the host gathers the same sequences from
its own copy.
"""

from __future__ import annotations

from array import array
from ctypes import c_uint
from itertools import chain
from typing import TYPE_CHECKING, Literal, Union, overload

from .._layers import _cpu_backend
from ._block_calls import Picked
from ._blocks import _check_learns_blocks
from ._sequences import Packed, train_source
from .._live import as_view

if TYPE_CHECKING:
    from ctypes import Array
    from types import TracebackType

    from typing_extensions import Self, Unpack

    from .._types import Batches, Codes, Device, Examples, Floats, Losses, SequenceSettings, Trained
    from ._gpu import DeviceFrames

    # The host's frames and targets, and in their place the addresses of the kept ones, how many examples there are and the
    # number of each sample's.
    Given = tuple[tuple[Union[Floats, None], Union[Floats, None]], Union[tuple[int, int, int, Array[c_uint]], None]]

# The buffer formats of integers, which a batch of example numbers may take.
_INTEGER_FORMATS = frozenset("bBhHiIlLqQnN")
# The most values the device indexes with its 32-bit counters.
_UINT_MAX = 2**32 - 1


class DeviceExamples:
    """Examples kept for `train_examples()`: each one sample's frames and targets at every step.

    `MultilayerGLE.keep_examples()` makes them. On CUDA, ROCm and Metal they
    are copied to the device once; the host keeps a copy as well, which it
    gathers sequences from where the device takes no part in a call. `shape` is
    (examples, steps, inputs, outputs) and `device` the device of the
    network that kept them. Any network of the same widths on that device
    trains on them. When gathering on the host, the examples retain one
    reusable pair of frame and target buffers for the last batch shape.
    """
    shape: tuple[int, int, int, int]

    def __init__(self, host: tuple[Floats, Floats], kept: tuple[DeviceFrames, DeviceFrames] | None, device: Device,
                 shape: tuple[int, int, int, int]) -> None:
        self._host, self._kept, self.device, self.shape = host, kept, device, shape
        self._scratch: dict[str, tuple[Floats | None, Floats | None]] = {}

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return f"DeviceExamples(shape={self.shape}, device={self.device!r})"


class _Gathered:
    """Sequences gathered from kept examples: `numbers` lists, sequence by sequence, each sample's example."""

    def __init__(self, examples: DeviceExamples, numbers: Codes, batch: int, storage: object = None) -> None:
        self._storage = storage
        self.examples, self.numbers, self.batch = examples, numbers, batch
        self.count = len(numbers) // batch
        self._buffers: tuple[Floats | None, Floats | None] | None = None

    def __enter__(self) -> Self:
        # Remove the pair for this synchronous training call. A nested or
        # concurrent call on the same examples must obtain independent storage.
        if self._buffers is not None:
            raise RuntimeError("this gather is already active")
        self._buffers = self.examples._scratch.pop("host", (None, None))
        return self

    def __exit__(self, error: type[BaseException] | None, value: BaseException | None,
                 traceback: TracebackType | None) -> None:
        buffers, self._buffers = self._buffers, None
        if error is None and buffers is not None and buffers[0] is not None:
            self.examples._scratch["host"] = buffers

    def given(self) -> Given:
        """No host frames or targets, and the kept examples with the numbers of each sequence's: the device
        gathers the sequences. Without examples on the device the host gathers them."""
        if self.examples._kept is None:
            return self.packed().given()
        frames, targets = self.examples._kept
        indices = (c_uint * len(self.numbers)).from_buffer(self.numbers)
        # The buffer export pins the allocation. Keep its replay lease too, so
        # another schedule cannot overwrite the contents during a submission.
        if self._storage is not None:
            indices._storage = self._storage  # type: ignore[attr-defined]  # a ctypes array takes attributes
        return (None, None), (frames.address, targets.address, len(self.examples), indices)

    def lessons(self) -> tuple[Floats, Floats]:
        """The frames and the targets of the examples, which the library gathers where the device does not."""
        return self.examples._host

    def picked(self) -> Picked:
        """Which examples make up the sequences."""
        return Picked(self.examples._kept, self.numbers)  # type: ignore[arg-type]  # numbers that `_numbers` packed

    def packed(self) -> Packed:
        """The sequences gathered on the host and packed as a call copies them to the device."""
        steps, inputs, outputs = self.examples.shape[1:]
        frames, targets = self.examples._host
        previous, wanted = self._buffers or (None, None)
        packed = _host_gathered(frames, self.numbers, (steps, self.batch, inputs), previous)
        labels = _host_gathered(targets, self.numbers, (steps, self.batch, outputs), wanted)
        if self._buffers is not None:
            self._buffers = packed, labels
        return Packed(packed, labels, 1, self.count)


def keep_examples(model: Trained, inputs: Examples, targets: Examples) -> DeviceExamples:
    """What `MultilayerGLE.keep_examples` does, for the network it is called on."""
    gpu, first, last = model._gpu, model._layers[0], model._layers[-1]
    if gpu is None or not gpu.learns_blocks:
        raise RuntimeError("examples are kept for train_examples(), which runs on a GPU backend that has the block "
                           "kernels")
    frames, (count, steps) = _examples_of(inputs, first.inputs, "inputs")
    wanted, wanted_shape = _examples_of(targets, last.outputs, "targets")
    if wanted_shape != (count, steps):
        raise ValueError("inputs and targets must hold the same examples of the same steps")
    if max(len(frames), len(wanted)) > _UINT_MAX:
        raise ValueError("examples exceed the GPU backend's 32-bit indexing limit")
    # Only a backend that gathers sequences on its device reads a device copy; elsewhere it would only take memory.
    kept = (gpu.keep_frames(frames), gpu.keep_frames(wanted)) if gpu.keeps_frames() and gpu.trains_sequences else None
    return DeviceExamples((frames, wanted), kept, model.device, (count, steps, first.inputs, last.outputs))


def train_examples(model: Trained, examples: DeviceExamples, batches: Batches,
                   **options: Unpack[SequenceSettings]) -> tuple[Losses, ...]:
    """What `MultilayerGLE.train_examples` does, for the network it is called on."""
    first, last = model._layers[0], model._layers[-1]
    _check_learns_blocks(model._gpu)
    if not isinstance(examples, DeviceExamples):
        raise TypeError("examples must be the DeviceExamples that keep_examples() returns")
    if examples.device != model.device:
        raise ValueError(f"examples are kept on {examples.device!r}, the network trains on {model.device!r}")
    if examples.shape[2:] != (first.inputs, last.outputs):
        raise ValueError(f"examples have {examples.shape[2]} inputs and {examples.shape[3]} outputs, the network "
                         f"{first.inputs} and {last.outputs}")
    numbers = _numbers(batches, len(examples), first.batch)
    with _Gathered(examples, numbers, first.batch) as source:
        return train_source(model, source, examples.shape[1], **options)


def _examples_of(values: Examples, width: int, name: str, *, immutable_snapshot: bool = False,
                 scratch: list[bytearray | None] | None = None, slot: int = 0) -> tuple[Floats, tuple[int, int]]:
    """Flat native FP32 data and the example and step counts.

    Buffer inputs can use an immutable snapshot. A contiguous view backed
    by bytes already supplies one.
    """
    try:
        view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        view = None
    copied = array("f")
    if view is None:
        # Snapshot each frame before a streaming producer reuses its values.
        count = steps = 0
        for example in values:  # type: ignore[union-attr]  # what is no buffer is iterable
            length = 0
            for frame in example:
                start = len(copied)
                copied.extend(iter(frame) if isinstance(frame, array) and frame.typecode != "f" else frame)
                if len(copied) - start != width:
                    raise ValueError(f"{name} expects shape (examples, steps, {width})")
                length += 1
                del frame
            if not count:
                steps = length
            elif length != steps:
                raise ValueError(f"{name} expects shape (examples, steps, {width})")
            count += 1
            del example
        shape = count, steps
    else:
        if view.ndim != 3 or view.shape is None or view.shape[2] != width:
            raise ValueError(f"{name} expects shape (examples, steps, {width}), received {view.shape}")
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}; convert to float32")
        shape = view.shape[0], view.shape[1]
        if view.nbytes:
            if immutable_snapshot:
                if view.c_contiguous and type(view.obj) is bytes:
                    return view.cast("B").cast("f"), shape
                if view.c_contiguous and scratch is not None:
                    storage = scratch[slot]
                    if storage is None or len(storage) < view.nbytes:
                        storage = scratch[slot] = bytearray(view.nbytes)
                    destination = memoryview(storage)[:view.nbytes]
                    if not _cpu_backend().copy_replay_input(view.cast("B"), destination):
                        raise RuntimeError("replay snapshot length changed")
                    return destination.cast("f"), shape
                if not view.c_contiguous:
                    slabs: list[bytes] = []
                    if _cpu_backend().snapshot_fp32_slabs(view, slabs):
                        return memoryview(slabs[0]).cast("f"), shape
                return memoryview(view.tobytes()).cast("f"), shape
            copied.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
    if not copied:
        raise ValueError(f"{name} must hold at least one example of one step")
    return copied, shape


@overload
def _numbers(batches: Batches, examples: int | None, batch: int) -> array[int]: ...
@overload
def _numbers(batches: Batches, examples: int | None, batch: int, *,
             for_replay: Literal[True]) -> bytes | bytearray | memoryview[int]: ...
def _numbers(batches: Batches, examples: int | None, batch: int, *,
             for_replay: bool = False) -> array[int] | bytes | bytearray | memoryview[int]:
    """The example numbers `batches` lists, of shape (sequences, batch), as native 32-bit unsigned integers, each
    checked to name one of `examples` examples. Without `examples` the caller checks the upper end.
    Replay checks can borrow contiguous buffers until the caller takes a snapshot."""
    try:
        view = (batches if type(batches) is memoryview
                else memoryview(batches))  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        view = None
    if view is None:
        # Convert indices before advancing a producer that may reuse both
        # its row and the objects implementing __index__ inside that row.
        packed = array("I")
        extend = packed.extend
        end = 0
        for row in batches:  # type: ignore[union-attr]  # what is no buffer is iterable
            end += batch
            try:
                try:
                    extend(row)
                except TypeError:
                    # array.extend requires matching typecodes for bulk copies.
                    if not isinstance(row, array) or row.typecode == "I":
                        raise
                    extend(iter(row))
            except OverflowError:
                raise ValueError(_outside(examples)) from None
            if len(packed) != end:
                raise ValueError(f"batches expects shape (sequences, {batch})")
            del row
    else:
        if view.ndim != 2 or view.shape is None or view.shape[1] != batch:
            raise ValueError(f"batches expects shape (sequences, {batch}), received {view.shape}")
        if view.format not in _INTEGER_FORMATS:
            raise TypeError(f"batches expects integers, received format {view.format!r}")
        if view.c_contiguous and view.format == "I":
            if for_replay and examples is None and view.nbytes:
                if type(view.obj) is bytes and len(view.obj) == view.nbytes:
                    return view.obj
                return view.cast("B")
            packed = array("I")
            packed.frombytes(view.cast("B"))
        elif view.c_contiguous and view.itemsize == 8 and view.nbytes:
            numbers = view.cast("B").cast("Q")
            if for_replay:
                return numbers
            storage = array("I", [0]) * len(numbers)
            limit = _UINT_MAX + 1 if examples is None else max(0, min(examples, _UINT_MAX + 1))
            if not _cpu_backend().narrow_example_indices(numbers, limit, storage):
                raise ValueError(_outside(examples))
            return storage
        else:
            try:
                packed = array("I", chain.from_iterable(view.tolist()))  # type: ignore[arg-type]  # nested by its shape
            except OverflowError:
                raise ValueError(_outside(examples)) from None
    if not packed:
        raise ValueError("batches must name the examples of at least one sequence")
    if examples is not None and not _cpu_backend().valid_examples(packed, examples):
        raise ValueError(_outside(examples))
    return bytearray(packed) if for_replay else packed


def _outside(examples: int | None) -> str:
    return "batches must name examples from 0" + ("" if examples is None else f" to {examples - 1}")


def _host_gathered(values: Floats, numbers: Codes, shape: tuple[int, int, int],
                   gathered: Floats | None = None) -> Floats:
    """The sequences `numbers` names, gathered on the host from examples laid out example by example and step by
    step, as a call lays out sequences: sequence by sequence, step by step, and sample by sample in a step."""
    steps, batch, width = shape
    size = len(numbers) * steps * width
    if gathered is None or len(gathered) != size:
        gathered = array("f", [0]) * size
    if not _cpu_backend().gather_examples(values, numbers, steps, batch, width, gathered):
        raise ValueError("example numbers and source storage must match the requested batch shape")
    return gathered

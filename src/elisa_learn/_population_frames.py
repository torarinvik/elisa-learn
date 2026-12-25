"""How the frames of networks that learn side by side become one buffer, as the library and a device take them."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, overload

from ._device_chunk import DeviceChunk, _owned
from ._layers import _sequence_buffer
from ._live import as_view

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._gpu_training._gpu import DeviceFrames, GPUTraining
    from ._types import Device, Floats, LayerShape, PopulationFrames


class PackedFrames:
    """What `GLEPopulation` does with frames, whose first are all of the first network."""

    if TYPE_CHECKING:
        _count: int
        _shape: Sequence[LayerShape]
        _device: Device
        _gpu: GPUTraining | None

    def to_device(self, inputs: PopulationFrames, targets: PopulationFrames) -> tuple[DeviceChunk, DeviceChunk]:
        """Inputs and targets packed once and kept on the population's device, as two DeviceChunks for train().

        They take the shapes train() accepts. On CUDA, ROCm and Metal the
        chunk is then copied to the device once rather than with every call;
        elsewhere it is packed once. A chunk serves any population of this one's shape on
        the same device.
        """
        if isinstance(inputs, DeviceChunk) or isinstance(targets, DeviceChunk):
            raise TypeError("inputs and targets are already kept on a device")
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        frames, wanted, steps = self._even(inputs, targets)
        kept = ((self._gpu.keep_frames(frames), self._gpu.keep_frames(wanted))
                if self._gpu is not None and self._gpu.keeps_frames() else (_owned(frames), _owned(wanted)))
        return (DeviceChunk(kept[0], self._device, (self._count, steps, batch, width)),
                DeviceChunk(kept[1], self._device, (self._count, steps, batch, outputs)))

    @overload
    def _even(self, inputs: PopulationFrames, targets: PopulationFrames) -> tuple[Floats, Floats, int]: ...
    @overload
    def _even(self, inputs: PopulationFrames | DeviceChunk,
              targets: PopulationFrames | DeviceChunk) -> tuple[Floats | DeviceFrames, Floats | DeviceFrames, int]: ...
    def _even(self, inputs: PopulationFrames | DeviceChunk,
              targets: PopulationFrames | DeviceChunk) -> tuple[Floats | DeviceFrames, Floats | DeviceFrames, int]:
        """Everybody's inputs and targets in a buffer each, and the steps that they last, of which there is at least one."""
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        frames, wanted = self._packed(inputs, width, "inputs"), self._packed(targets, outputs, "targets")
        steps = len(frames) // (self._count * batch * width)
        if len(wanted) != self._count * steps * batch * outputs:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        return frames, wanted, steps

    @overload
    def _packed(self, values: PopulationFrames, width: int, name: str) -> Floats: ...
    @overload
    def _packed(self, values: PopulationFrames | DeviceChunk, width: int, name: str) -> Floats | DeviceFrames: ...
    def _packed(self, values: PopulationFrames | DeviceChunk, width: int, name: str) -> Floats | DeviceFrames:
        """Every network's chunk in one FP32 buffer, without copying an already packed one."""
        if isinstance(values, DeviceChunk):
            return self._kept_values(values, width, name)
        view = self._packed_view(values, width, name)
        if view is not None:
            return view
        chunks = self._chunks(values, width, name)
        if any(len(chunk) != len(chunks[0]) for chunk in chunks):
            raise ValueError(f"{name} must hold the same number of frames for every network")
        packed = array("f")
        for chunk in chunks:
            packed.frombytes(memoryview(chunk).cast("B"))
        return packed

    def _kept_values(self, chunk: DeviceChunk, width: int, name: str) -> Floats | DeviceFrames:
        """What `chunk` holds, once it is known to fit this population."""
        if chunk.device != self._device:
            raise ValueError(f"{name} are kept on {chunk.device!r}, not on the population's {self._device!r}")
        if chunk.shape[0] != self._count or chunk.shape[2:] != (self._shape[0][0], width):
            raise ValueError(f"{name} were kept with shape {chunk.shape}, which does not fit this population")
        return chunk._values

    def _packed_view(self, values: PopulationFrames, width: int, name: str) -> memoryview[float] | None:
        """A flat view of a (networks, steps, batch, width) FP32 buffer, or None for other input."""
        try:
            view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
        except TypeError:
            return None
        if view.ndim != 4 or view.shape is None:
            return None
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}")
        if view.shape[0] != self._count:
            raise ValueError(f"{name} expects {self._count} networks, received {view.shape[0]}")
        if view.shape[2:] != (self._shape[0][0], width):
            raise ValueError(f"{name} expects shape (networks, steps, {self._shape[0][0]}, {width}), "
                             f"received {view.shape}")
        return view.cast("B").cast("f") if view.c_contiguous else memoryview(view.tobytes()).cast("f")

    def _sequences(self, inputs: PopulationFrames, targets: PopulationFrames) -> tuple[list[Floats], list[Floats], int]:
        """Each network's packed inputs and targets, and the number of frames they all hold."""
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        sources, wanted = self._chunks(inputs, width, "inputs"), self._chunks(targets, outputs, "targets")
        steps = len(sources[0]) // (batch * width)
        if any(len(source) != steps * batch * width for source in sources) or any(
                len(target) != steps * batch * outputs for target in wanted):
            raise ValueError("every network's inputs and targets must hold the same number of frames")
        return sources, wanted, steps

    def _held_out(self, lessons: tuple[PopulationFrames, PopulationFrames]) -> tuple[Floats, Floats]:
        """Inputs and targets of at least one frame as two flat buffers."""
        *held, count = self._sequences(*lessons)
        if count == 0:
            raise ValueError("targets must contain at least one frame")
        return self._joined(lessons, held)

    def _joined(self, lessons: tuple[PopulationFrames, PopulationFrames],
                sequences: Sequence[Sequence[Floats]]) -> tuple[Floats, Floats]:
        """Inputs and targets as two flat buffers, copied only where they are not one buffer each already."""
        return (self._in_one(lessons[0], sequences[0], self._shape[0][1], "inputs"),
                self._in_one(lessons[1], sequences[1], self._shape[-1][2], "targets"))

    def _in_one(self, values: PopulationFrames, chunks: Sequence[Floats], width: int, name: str) -> Floats:
        """`values`, whose networks' sequences are `chunks`, as one flat buffer."""
        view = self._packed_view(values, width, name)
        if view is not None:
            return view
        flat = array("f")
        for chunk in chunks:
            flat.frombytes(memoryview(chunk).cast("B"))
        return flat

    def _chunks(self, values: PopulationFrames | DeviceChunk, width: int, name: str) -> list[Floats]:
        """One packed FP32 sequence per network."""
        if isinstance(values, DeviceChunk):
            raise TypeError(f"{name} kept by to_device() go to train() only")
        batch = self._shape[0][0]
        flat = self._packed_view(values, width, name)
        if flat is not None:
            size = len(flat) // self._count
            return [flat[position * size:(position + 1) * size] for position in range(self._count)]
        chunks = list(values)  # type: ignore[arg-type]  # a buffer without an iterator is refused as Python says it
        if len(chunks) != self._count:
            raise ValueError(f"{name} expects {self._count} networks, received {len(chunks)}")
        return [_sequence_buffer(chunk, batch, width, f"{name}[{position}]")
                for position, chunk in enumerate(chunks)]

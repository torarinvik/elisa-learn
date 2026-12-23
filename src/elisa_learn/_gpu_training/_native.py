"""The backends' native libraries: loading one once per process with its kernels, and the views through which
host memory crosses into it. `_signatures` gives the entry points their C signatures.

A device is a backend's name, for its default device, or the name and the
number of one of its devices, such as "cuda:1".
"""

from __future__ import annotations

import atexit
from ctypes import (CDLL, Structure, addressof, byref, c_char_p, c_float, c_size_t, c_uint, c_void_p, cast,
                    create_string_buffer)
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Union

from .._devices import _device_kind, _device_number
from ._signatures import _declare, _declare_blocks
from .._live import as_view

if TYPE_CHECKING:
    from ctypes import Array

    from .._types import Device, Floats

    # What owns the memory that a backend reads, None where it reads nothing.
    Owner = Union[c_char_p, Array[c_float], None]

# Each backend's library, loaded once, by the backend's name.
_LIBRARIES: dict[str, tuple[CDLL, Path]] = {}
# Each device's library, and its kernels compiled once where the backend shares them, for every trainer of the process.
_BACKENDS: dict[str, tuple[CDLL, Path, int | None]] = {}
_BACKENDS_LOCK = Lock()


def _kernel_source(kind: str, library: Path) -> bytes:
    """The kernels shipped beside the backend library: source Metal compiles, PTX the CUDA driver
    compiles, or a code object HIP loads as it is."""
    if kind == "metal":
        return (library.with_name("_metal_sources") / "training_kernels.metal").read_bytes()
    if kind == "rocm":
        return library.with_name("_rocm_kernels.hsaco").read_bytes()
    return library.with_name("_cuda_kernels.ptx").read_bytes()


# The block kernels CUDA and ROCm compile apart, which a trainer loads the first time it learns in blocks.
_BLOCK_KERNELS = {"cuda": "_cuda_block_kernels.ptx", "rocm": "_rocm_block_kernels.hsaco"}


def _block_kernels(kind: str, library: Path) -> bytes | None:
    """The compiled block kernels shipped beside a CUDA or ROCm backend library, or None where they were not built."""
    path = library.with_name(_BLOCK_KERNELS[kind]) if kind in _BLOCK_KERNELS else None
    return path.read_bytes() if path is not None and path.exists() else None


def _backend(device: Device) -> tuple[CDLL, Path, int | None]:
    """The loaded library of `device`'s backend, the path it was loaded from, and the kernels compiled once for
    `device`, or None where each trainer compiles its own."""
    with _BACKENDS_LOCK:
        if device not in _BACKENDS:
            kind, number = _device_kind(device), _device_number(device)
            native, library = _library(kind)
            if number is not None:
                _check_number(native, kind, number)
            _BACKENDS[device] = (native, library, _compiled(native, library, kind, number))
        return _BACKENDS[device]


def _library(kind: str) -> tuple[CDLL, Path]:
    """The library of backend `kind`, loaded and declared once, and the path it lies at."""
    if kind not in _LIBRARIES:
        extension = ".dylib" if kind == "metal" else ".so"
        # The backend libraries lie in the package beside this subpackage.
        library = Path(__file__).parent.with_name("_" + kind + extension)
        try:
            native = CDLL(str(library))
        except OSError as error:
            raise RuntimeError(f"unable to load the {kind} backend; run make {kind}: {error}") from error
        _declare(native)
        if hasattr(native, "elisa_gpu_run_blocks"):
            _declare_blocks(native)
        _LIBRARIES[kind] = (native, library)
    return _LIBRARIES[kind]


def _compiled(native: CDLL, library: Path, kind: str, number: int | None) -> int | None:
    """The kernels compiled once for device `number` of backend `kind`, its default where `number` is None, for its
    trainers to share; None where the backend compiles them for each trainer."""
    if not hasattr(native, "elisa_gpu_compile"):
        return None
    error = create_string_buffer(1024)
    source = _kernel_source(kind, library)
    compiled = (native.elisa_gpu_compile(source, error, len(error)) if number is None
                else native.elisa_gpu_compile_on(number, source, error, len(error)))
    if not compiled:
        raise RuntimeError(f"{kind}: {error.value.decode(errors='replace')}")
    blocks = library.with_name("_metal_sources") / "block_kernels.metal"
    if hasattr(native, "elisa_gpu_compile_blocks") and blocks.exists():
        if not native.elisa_gpu_compile_blocks(compiled, blocks.read_bytes(), error, len(error)):
            raise RuntimeError(f"{kind}: {error.value.decode(errors='replace')}")
    # Trainers hold their own references, so the shared kernels can go first at exit.
    atexit.register(native.elisa_gpu_release_compiled, compiled)
    return compiled


def _check_number(native: CDLL, kind: str, number: int) -> None:
    """Refuse device `number` where backend `kind` has no device of that number."""
    if not hasattr(native, "elisa_gpu_device_count"):
        raise RuntimeError(f"this {kind} backend was built before devices could be chosen by number; run make {kind}")
    count = _device_count(native)
    if number >= count:
        named = "one device, numbered 0" if count == 1 else f"{count} devices" + (f", numbered 0 to {count - 1}"
                                                                                  if count else "")
        raise RuntimeError(f"{kind}:{number} names a device this machine does not have: the {kind} backend sees "
                           f"{named}")


def _device_count(native: CDLL) -> int:
    """How many devices a loaded backend sees."""
    count, error = c_uint(), create_string_buffer(1024)
    if not native.elisa_gpu_device_count(byref(count), error, len(error)):
        raise RuntimeError(error.value.decode(errors="replace"))
    return count.value


def device_count(kind: str) -> int:
    """How many devices backend `kind` sees on this machine: none where it is not built or cannot load."""
    try:
        native, _ = _library(kind)
        return _device_count(native) if hasattr(native, "elisa_gpu_device_count") else 1
    except (RuntimeError, OSError):
        return 0


class _View(Structure):
    """Host memory a backend reads or fills, with how many values it holds, as an Elisa `view` lays them out in a
    record."""
    _fields_ = [("data", c_void_p), ("len", c_size_t)]


def _view(values: Floats | Array[c_uint] | None) -> tuple[_View, Owner]:
    """A view of `values` for the backend, and the ctypes object that owns the memory it points at, which must
    stay alive until the call that reads the view returns. None or no values give an empty view."""
    if values is None or not len(values):
        return _View(None, 0), None
    owner = _pointer(values)
    return _View(_address(owner), len(values)), owner


def _address(owner: Owner) -> int | None:
    """The address of the memory a ctypes object from `_pointer` reads, or zero for none."""
    if owner is None:
        return 0
    return cast(owner, c_void_p).value if isinstance(owner, c_char_p) else addressof(owner)


def _pointer(values: Floats | Array[c_uint]) -> Owner:
    """A ctypes object that reads `values` in place, or a copy where they are read-only; None for no values."""
    if not len(values):
        return None
    view = as_view(values)
    if type(view.obj) is bytes and view.nbytes == len(view.obj):
        # A full view starts at the first byte. ctypes keeps this owner alive
        # until native submission, including any asynchronous upload, finishes.
        return c_char_p(view.obj)
    buffer_type = c_float * len(values)
    return (buffer_type.from_buffer_copy(values) if view.readonly
            else buffer_type.from_buffer(values))

"""Checks that turn the numbers and buffers callers pass into what every backend takes."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from glob import glob
from math import isfinite
from operator import index
from typing import TYPE_CHECKING, SupportsIndex
import os
from ._live import LiveValues, as_view

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._layers import DenseGLE
    from ._types import AlignmentRule, Matrix, Floats

# Multiplication always creates independent storage, including for one value.
_ZERO = array("f", [0.0])

# Past this many threads the wide layers gain little, so more must be asked for.
_DEFAULT_THREAD_LIMIT = 16
# A population whose chunk fits in half the shared cache gains from up to this many: its networks share nothing.
_SMALL_POPULATION_THREAD_LIMIT = 32
# Noise seeds and step counts are 32-bit on every backend.
_COUNTER_RANGE = 2**32


def _buffer(values: Matrix, size: int, name: str) -> array[float]:
    try:
        # bytes and bytearray are numeric sequences here. Passing either
        # directly to array() would reinterpret groups of four bytes as FP32.
        result = array("f", iter(values) if isinstance(
            values, (bytes, bytearray)) else values)  # type: ignore[arg-type]  # what holds no numbers is refused here
    except TypeError as error:
        raise TypeError(f"{name} expects numeric FP32 input of length {size}") from error
    if len(result) != size:
        raise ValueError(f"{name} expects {size} values, received {len(result)}")
    return result


def _matrix(values: Matrix, rows: int, columns: int, name: str, *, state: Sequence[Floats] = (),
            borrow: bool = False) -> Floats:
    """Normalize flat iterables and row-major FP32 matrices for the native view."""
    # Copy an already flat FP32 array directly, preserving snapshot semantics.
    if type(values) is array and not borrow and values.typecode == "f" and len(values) == rows * columns:
        return values[:]
    try:
        view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        if (isinstance(values, Sequence) and not isinstance(values, str) and len(values)
                and isinstance(values[0], (Sequence, array))):
            if len(values) != rows:
                raise ValueError(f"{name} expects {rows} rows, received {len(values)}")
            result = array("f")
            for position, row in enumerate(values):
                if not isinstance(row, (Sequence, array)) or len(row) != columns:
                    raise ValueError(f"{name} row {position} expects {columns} values")
                try:
                    result.extend(iter(row))
                except TypeError as error:
                    raise TypeError(
                        f"{name} row {position} expects numeric FP32 input of length {columns}"
                    ) from error
            return result
        return _buffer(values, rows * columns, name)

    if view.ndim == 1 and view.format != "f":
        return _buffer(values, rows * columns, name)
    if view.shape not in ((rows * columns,), (rows, columns)):
        raise ValueError(f"{name} expects {rows} by {columns} or {rows * columns} flat values, received {view.shape}")
    if view.format != "f":
        raise TypeError(f"{name} expects a native FP32 matrix, received format {view.format!r}")

    # An array owns its allocation. Other exporters can hide a shared base
    # (for example through frombuffer), so snapshot those before state updates.
    if borrow and view.c_contiguous and type(view.obj) in (array, bytes) and all(
        view.obj is not (field.obj if type(field) is memoryview else field.view.obj if isinstance(field, LiveValues) else field) for field in state
    ):
        return view if view.ndim == 1 else view.cast("B").cast("f")  # type: ignore[return-value]  # FP32, as checked above
    result = array("f")
    result.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
    return result


def _available_cpus() -> int:
    """How many CPUs this process may run on."""
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        return len(affinity(0))
    return os.cpu_count() or 1


# Where Linux describes the caches of the first CPU, one directory per cache.
_CACHE_DIRECTORIES = "/sys/devices/system/cpu/cpu0/cache/index*"
_SIZE_UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}


def _cache_bytes(directory: str) -> int:
    """The size of the cache `directory` describes, or zero where it cannot be read."""
    try:
        with open(os.path.join(directory, "size"), encoding="ascii") as handle:
            size = handle.read().strip()
    except OSError:
        return 0
    scale = _SIZE_UNITS.get(size[-1:], 1)
    digits = size[:-1] if size[-1:] in _SIZE_UNITS else size
    return int(digits) * scale if digits.isdigit() else 0


def _shared_cache_bytes() -> int:
    """The size of the largest cache the first CPU has, the one its cores share, or zero where the system does not say."""
    return max((_cache_bytes(directory) for directory in glob(_CACHE_DIRECTORIES)), default=0)


def _thread_count(threads: SupportsIndex | None) -> int:
    """The number of CPU threads to offer the backend: the caller's, or one per available core."""
    if threads is None:
        return min(_available_cpus(), _DEFAULT_THREAD_LIMIT)
    count = index(threads)
    if count < 1:
        raise ValueError("threads must be at least 1")
    return count


def _population_thread_count(threads: SupportsIndex | None, chunk_bytes: int, networks: int) -> int:
    """
    The number of CPU threads to offer a population of `networks` networks
    whose chunk takes `chunk_bytes`: the caller's, or the default. A
    population with more networks than the default has threads, whose chunk
    fits in half the shared cache, takes one per available CPU instead, up to
    a higher limit and one per network: its networks share nothing, and a
    core's second thread hides the first one's waits. A larger chunk keeps
    the default, as two threads on one core would then take turns evicting
    each other's data.
    """
    if threads is not None:
        return _thread_count(threads)
    default = _thread_count(None)
    if networks > default and 0 < 2 * chunk_bytes <= _shared_cache_bytes():
        return min(_available_cpus(), _SMALL_POPULATION_THREAD_LIMIT, networks)
    return default


def _time_constants(values: Iterable[float], count: int, name: str) -> array[float]:
    """One positive, finite FP32 time constant per neuron."""
    constants = _buffer(values, count, name)
    if not all(isfinite(value) and value > 0 for value in constants):
        raise ValueError(f"{name} expects positive, finite time constants")
    return constants


def _finite_fp32(value: float, name: str) -> float:
    """A finite FP32 number."""
    # Disabled options already have an exact FP32 representation, including -0.0.
    if type(value) is float and value == 0.0:
        return value
    try:
        rate = array("f", [value])[0]
    except (TypeError, OverflowError) as error:
        raise type(error)(f"{name} expects a finite FP32 number") from error
    if not isfinite(rate):
        raise ValueError(f"{name} expects a finite FP32 number")
    return rate


def _eta_scale(value: float, name: str = "eta_scale") -> float:
    """A learning rate or a layer's scale of one: a finite FP32 number, at least zero."""
    scale = _finite_fp32(value, name)
    if scale < 0:
        raise ValueError(f"{name} must not be negative")
    return scale


def _plasticity(shares: float | Iterable[float] | None, outputs: int, inputs: int) -> array[float]:
    """The share of its step that each of a layer's weights and then each of its biases takes, or nothing for None.

    One number holds for the whole layer, and one for each neuron for its
    bias and the weights into it.
    """
    size = outputs * inputs + outputs
    if shares is None:
        return array("f")
    if isinstance(shares, (int, float)):
        values = array("f", [shares]) * size
    else:
        values = array("f", shares)
        if len(values) == outputs:
            weights = array("f")
            for share in values:
                weights.extend(array("f", [share]) * inputs)
            values = weights + values
    if len(values) != size:
        raise ValueError(f"plasticity expects a number, one for each of {outputs} neurons, or one for each of {size} "
                         "weights and biases")
    if not all(isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("plasticity must be finite and not negative")
    return values


def _weight_keep(eta: float, weight_decay: float) -> float:
    """What each step multiplies the forward weights by: one less eta times the weight decay.

    Worked out once in FP32 so every backend scales by the same number.
    """
    decay = _finite_fp32(weight_decay, "weight_decay")
    if decay < 0:
        raise ValueError("weight_decay must not be negative")
    if decay == 0.0 and type(eta) is float and isfinite(eta):
        return 1.0
    keep = array("f", [1.0 - array("f", [eta * decay])[0]])[0]
    if not keep > 0:
        raise ValueError("eta times weight_decay must be less than one")
    return keep


def _momentum(value: float) -> float:
    """What carries each velocity from one step to the next: a finite FP32 number from zero up to one."""
    momentum = _finite_fp32(value, "momentum")
    if not 0 <= momentum < 1:
        raise ValueError("momentum must be at least zero and less than one")
    return momentum


def _check_time_constants(layer: DenseGLE, dt: float) -> None:
    """Refuse a layer whose own time constants are shorter than the step."""
    for name in ("tau_m", "tau_r"):
        if getattr(layer, name) is not None and min(getattr(layer, name)) < dt:
            raise ValueError(f"every {name} must be at least dt")


def _alignment(pal_noise: float, pal_rate: float, pal_decay: float | None, pal_seed: SupportsIndex,
               step: int) -> AlignmentRule:
    """Phaseless Alignment Learning settings, as every backend takes them."""
    deviation = _finite_fp32(pal_noise, "pal_noise")
    if pal_decay is None:
        decay = 0.0 if deviation == 0.0 else array("f", [deviation * deviation])[0]
    else:
        decay = _finite_fp32(pal_decay, "pal_decay")
    if deviation < 0 or decay < 0:
        raise ValueError("pal_noise and pal_decay must not be negative")
    try:
        seed = index(pal_seed)
    except TypeError as error:
        raise TypeError("pal_seed expects an integer") from error
    if not 0 <= seed < _COUNTER_RANGE:
        raise ValueError("pal_seed must be a nonnegative 32-bit integer")
    return {"deviation": deviation, "rate": _finite_fp32(pal_rate, "pal_rate"), "decay": decay,
            "seed": seed, "first_step": step % _COUNTER_RANGE}


def _step_parameters(steps: SupportsIndex, dt: float, tau_m: float, tau_r: float,
                     eta: float) -> tuple[int, float, float, float, float]:
    try:
        steps = index(steps)
    except TypeError as error:
        raise TypeError("steps expects a nonnegative integer") from error
    if steps < 0:
        raise ValueError("steps expects a nonnegative integer")

    # Indexed writes convert each number once. array.append can invoke a
    # custom __float__ twice, changing the value between checks and storage.
    names = ("dt", "tau_m", "tau_r", "eta")
    parameters = _ZERO * len(names)
    for position, value in enumerate((dt, tau_m, tau_r, eta)):
        try:
            parameters[position] = value
        except TypeError as error:
            raise TypeError(f"{names[position]} expects a finite FP32 number") from error
        except OverflowError as error:
            raise OverflowError(f"{names[position]} expects a finite FP32 number") from error
        except ValueError as error:
            raise ValueError(f"{names[position]} expects a finite FP32 number") from error
        if not isfinite(parameters[position]):
            raise ValueError(f"{names[position]} expects a finite FP32 number")
    dt, tau_m, tau_r, eta = parameters
    if dt <= 0:
        raise ValueError("dt must be positive after FP32 conversion")
    if tau_m < dt:
        raise ValueError("tau_m must be at least dt")
    if tau_r < dt:
        raise ValueError("tau_r must be at least dt")
    return steps, dt, tau_m, tau_r, eta

"""Fingerprint a distribution of the Python API and a selected native backend."""

from __future__ import annotations

from hashlib import sha256
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import TYPE_CHECKING

from ._devices import _check_device, _device_kind

if TYPE_CHECKING:
    from ._types import Device

_ARTIFACTS = {
    "cpu": tuple(f"_cpu{suffix}" for suffix in EXTENSION_SUFFIXES),
    "cuda": ("_cuda.so", "_cuda_kernels.ptx", "_cuda_block_kernels.ptx"),
    "rocm": ("_rocm.so", "_rocm_kernels.hsaco", "_rocm_block_kernels.hsaco"),
    "metal": ("_metal.dylib", "_metal_sources/training_kernels.metal", "_metal_sources/block_kernels.metal"),
}

# The library that takes long fits and learning-rate schedules on the CPU.
_LIBRARY = "_library.*"


def build_fingerprint(device: Device) -> str:
    """Return a SHA-256 pin for the Python package and the built artifacts for device."""
    _check_device(device)
    root = Path(__file__).parent
    kind = _device_kind(device)
    groups = [sorted(root.glob(pattern)) for pattern in _ARTIFACTS[kind]]
    if not (any(groups) if kind == "cpu" else all(groups)):
        raise ValueError(f"cannot fingerprint an unbuilt {device} backend")
    if kind == "cpu":
        groups.append(sorted(root.glob(_LIBRARY)))
    digest = sha256()
    for path in sorted([*root.rglob("*.py"), *(path for group in groups for path in group)]):
        digest.update(str(path.relative_to(root).as_posix()).encode("utf-8") + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()

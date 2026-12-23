"""The C signatures of the entry points the GPU backend libraries export.

Host memory crosses as a view, a pointer and a length, so the backend
checks every copy against the length the view carries; the room for a
failure's message, every entry point's last parameter, is a view too.
"""

from __future__ import annotations

from ctypes import c_char_p, c_float, c_int, c_size_t, c_uint, c_ulonglong, c_void_p
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ctypes import CDLL
    from types import SimpleNamespace

# The C parameters of an exported function's view parameter: where its values start, and how many there are.
_VIEW = [c_void_p, c_size_t]


def _declare(native: CDLL) -> None:
    """Give the entry points every backend exports their C signatures."""
    native.elisa_gpu_create.argtypes = [c_char_p, *_VIEW, *_VIEW]
    native.elisa_gpu_create.restype = c_void_p
    native.elisa_gpu_destroy.argtypes = [c_void_p]
    native.elisa_gpu_destroy.restype = None
    native.elisa_gpu_held_bytes.argtypes = [c_void_p]
    native.elisa_gpu_held_bytes.restype = c_ulonglong
    native.elisa_gpu_read.argtypes = [c_void_p, *_VIEW, *_VIEW]
    native.elisa_gpu_zero.argtypes = [c_void_p, *_VIEW, *_VIEW]
    native.elisa_gpu_run.argtypes = [
        c_void_p, c_void_p, c_uint, c_void_p, c_void_p, c_uint, c_uint,
        c_uint, c_uint, c_float, c_float, c_float, c_float, c_float, c_float,
        c_float, c_float, c_float, c_uint, c_uint, c_void_p,
        c_void_p, c_void_p, c_void_p, c_void_p, *_VIEW,
    ]
    # Layer count is followed by the network count. The rest matches elisa_gpu_run.
    native.elisa_gpu_run_networks.argtypes = [
        c_void_p, c_void_p, c_uint, c_uint, *native.elisa_gpu_run.argtypes[3:]]
    if hasattr(native, "elisa_gpu_keep"):
        native.elisa_gpu_keep.argtypes = [*_VIEW, c_void_p, *_VIEW]
        native.elisa_gpu_keep.restype = c_int
        native.elisa_gpu_release_kept.argtypes = [c_void_p]
        native.elisa_gpu_release_kept.restype = None
        native.elisa_gpu_run_networks_kept.argtypes = native.elisa_gpu_run_networks.argtypes
    if hasattr(native, "elisa_gpu_train_pass"):
        # The layer count and the batch, then the rule, the course, the room, the flag that cancels the pass, what it
        # hands back, and the message.
        native.elisa_gpu_train_pass.argtypes = [c_void_p, c_void_p, c_uint, c_uint, *[c_void_p] * 5, *_VIEW]
    if hasattr(native, "elisa_gpu_compile"):
        native.elisa_gpu_compile.argtypes = [c_char_p, *_VIEW]
        native.elisa_gpu_compile.restype = c_void_p
        # The compiled kernels, the initial model state as a view, and the message.
        native.elisa_gpu_create_compiled.argtypes = [c_void_p, *_VIEW, *_VIEW]
        native.elisa_gpu_create_compiled.restype = c_void_p
        native.elisa_gpu_release_compiled.argtypes = [c_void_p]
        native.elisa_gpu_release_compiled.restype = None
    _declare_choices(native)


def _declare_choices(native: CDLL) -> None:
    """Give the entry points that open a numbered device, count the devices and report the block buffer their C
    signatures, where the backend was built with them."""
    # The device's number, then what the entry point without a number takes.
    numbered = {"elisa_gpu_create_on": ([c_uint, c_char_p, *_VIEW, *_VIEW], c_void_p),
                "elisa_gpu_compile_on": ([c_uint, c_char_p, *_VIEW], c_void_p),
                "elisa_gpu_keep_on": ([c_uint, *_VIEW, c_void_p, *_VIEW], c_int),
                # Where the count goes, then the message.
                "elisa_gpu_device_count": ([c_void_p, *_VIEW], c_int),
                # The trainer, room for the address, the count and the stream or queue, then the message.
                "elisa_gpu_block_memory": ([c_void_p, *_VIEW, *_VIEW], c_int)}
    for name, (arguments, result) in numbered.items():
        if hasattr(native, name):
            getattr(native, name).argtypes, getattr(native, name).restype = arguments, result


def _declare_blocks(native: CDLL | SimpleNamespace) -> None:
    """Give the entry points of block learning their C signatures. Metal compiles its block kernels; CUDA and ROCm
    load theirs."""
    if hasattr(native, "elisa_gpu_compile_blocks"):
        native.elisa_gpu_compile_blocks.argtypes = [c_void_p, c_char_p, *_VIEW]
    if hasattr(native, "elisa_gpu_load_blocks"):
        native.elisa_gpu_load_blocks.argtypes = [c_void_p, c_char_p, *_VIEW]
    # Each copy takes the trainer, a view of the host's values, the first device value and the message.
    for name in ("elisa_gpu_write", "elisa_gpu_read_blocks", "elisa_gpu_write_blocks"):
        getattr(native, name).argtypes = [c_void_p, *_VIEW, c_uint, *_VIEW]
    if hasattr(native, "elisa_gpu_newton"):
        # The move, then the layer count and the network count, then the move's number and the rows of the
        # diagonal blocks a fold keeps and a step reads.
        native.elisa_gpu_newton.argtypes = [c_void_p, c_uint, c_uint, c_uint, c_float, c_uint, *_VIEW]
        for name in ("elisa_gpu_read_curvature", "elisa_gpu_write_curvature"):
            getattr(native, name).argtypes = [c_void_p, *_VIEW, c_uint, *_VIEW]
        # The layer count and the network count, then the network, its damping and its factors' correction.
        native.elisa_gpu_invert_curvature.argtypes = [c_void_p, c_uint, c_uint, c_uint, c_float, c_float, c_uint,
                                                      *_VIEW]
    if hasattr(native, "elisa_gpu_keeps_curvature"):
        native.elisa_gpu_keeps_curvature.argtypes = [c_void_p]
        native.elisa_gpu_keeps_curvature.restype = c_int
    if hasattr(native, "elisa_gpu_train_sequences"):
        # The layer and network counts, the batch and the steps of every sequence together, then the call's time,
        # plan, inputs and Gauss-Newton schedule, the losses, the outcome and the message.
        native.elisa_gpu_train_sequences.argtypes = [c_void_p, c_void_p, c_uint, c_uint, c_uint, c_uint, *[c_void_p] * 5,
                                                     *_VIEW]
    if hasattr(native, "elisa_gpu_train_prediction_replay"):
        native.elisa_gpu_train_prediction_replay.argtypes = [
            c_void_p, c_void_p, c_uint, c_uint, c_uint, c_uint, *[c_void_p] * 5, c_uint, *_VIEW]
    # Layer count is followed by the network count; the plan by the losses, the recorded rates and the passes taken.
    native.elisa_gpu_run_blocks.argtypes = [
        c_void_p, c_void_p, c_uint, c_uint, c_void_p, c_void_p, c_uint, c_uint,
        c_float, c_float, c_float, c_float, c_float, c_void_p, c_void_p, c_void_p, c_void_p, *_VIEW]

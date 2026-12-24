"""Learning from an aim of a network's outputs on a GPU, with every block of a call taken in one call of the C library."""

from __future__ import annotations

from array import array
from ctypes import (
    POINTER,
    Structure,
    addressof,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
    create_string_buffer,
)
from functools import lru_cache
from typing import TYPE_CHECKING, Final, NamedTuple

from .._library_binding import Cancellation, explained, flag, functions, lent
from .._owned import MOMENTS
from ..networks._dense_network import (
    _CELLS,
    _COUNTS,
    _REALS,
    _frames,
    _reals,
    described_counts,
)
from ._block_calls import watched

if TYPE_CHECKING:
    from collections.abc import Callable

    from .._network import MultilayerGLE
    from .._types import AdamRule, Dynamics, Floats, Goal

_MESSAGE: Final = 1024
_FAILED: Final = 21


class Practice(NamedTuple):
    """How a practice goes: how many steps each block has, an objective's goal, how long steps last, how they move the
    weights, and when to stop early, with a patience of 0 for never."""

    block: int
    goal: Goal
    timing: Dynamics
    eta: float
    weight_decay: float
    momentum: float
    nesterov: bool
    adam: AdamRule
    patience: int
    margin: float


class _Rule(Structure):
    """`ElisaLearnCreditRule`."""

    _fields_ = [*((name, c_double) for name in ("eta", "weight_decay", "momentum", "second_decay", "epsilon")),
                *((name, c_uint32) for name in ("nesterov", "adam"))]


class _Block(Structure):
    """`ElisaLearnCreditBlock`."""

    _fields_ = [*((name, c_double) for name in ("dt", "tau_m", "tau_r")), *((name, c_uint64) for name in ("steps", "rows")),
                *((name, c_uint32) for name in ("fresh", "threads"))]


class _Practice(Structure):
    """`ElisaLearnPractice`."""

    _fields_ = [*((name, c_uint64) for name in ("rows", "count", "seed", "patience")), ("margin", c_double),
                ("aim", c_uint32), *((name, c_float) for name in ("weight", "floor", "even")),
                *((name, c_uint32) for name in ("parts", "any_right", "shuffled", "threads"))]


# The parameters of the function, as elisa_learn_credit.h declares them.
SIGNATURES: Final = {"practise_live": (
    *_COUNTS, *_COUNTS, POINTER(c_uint32), c_size_t, POINTER(_Rule), POINTER(_Block), POINTER(_Practice), *_CELLS, *_CELLS,
    *_CELLS, *_REALS, *_COUNTS, c_char_p, c_size_t, POINTER(c_uint32))}


@lru_cache(maxsize=1)
def _practise() -> Callable[..., int]:
    return functions("credit_", SIGNATURES, c_int32)["practise_live"]


def lent_out(network: MultilayerGLE, call: Callable[[tuple[object, ...], tuple[object, ...]], int]) -> int:
    """The status of a call of the library on a network's trainer, or the error that the device raised.

    `call` gets the arguments that say where the network is, and those that receive the device's message. The network
    then counts the steps that the call took.
    """
    gpu, layers = network._gpu, network._layers
    assert gpu is not None and gpu._handle is not None  # a network on the CPU learns by the backend's own calls
    counts = described_counts(layers[0].batch, [layers[0].inputs, *(layer.outputs for layer in layers)], [0] * len(layers),
                              moments=gpu.counts[MOMENTS])
    counts[2:4] = array("Q", (network._steps, network._adam_steps))
    message = create_string_buffer(_MESSAGE)
    live = array("Q", (gpu._library._handle, gpu._handle, addressof(gpu._layout), gpu._count))
    with gpu._lock:
        gpu._check_state()
        gpu._hold_blocks()
        gpu._set_time_rate(0.0)
        try:
            status = call((*lent(live, c_uint64, "Q"), *lent(counts, c_uint64, "Q"), gpu._dynamic, len(gpu._dynamic)),
                          (message, _MESSAGE))
        finally:
            network._steps, network._adam_steps = counts[2:4]
            network._block_learner.continues = False
        gpu._failed = status == _FAILED
    if status == _FAILED:
        raise RuntimeError(message.value.decode(errors="replace") or explained(status))
    return status


def practise(network: MultilayerGLE, practice: Practice, inputs: Floats, targets: Floats,
             epochs: int) -> array[float] | None:
    """Learn from many blocks, each from rest, and return the mean loss of each epoch there was.

    None says that something does not fit or that a loss is not a number.
    """
    first, goal, adam = network._layers[0], practice.goal, practice.adam
    rule = _Rule(practice.eta, practice.weight_decay, practice.momentum, adam["second_decay"], adam["epsilon"],
                 practice.nesterov, adam["stepping"])
    block = _Block(*(practice.timing[name] for name in ("dt", "tau_m", "tau_r")), practice.block, 0, 1, 1)
    settings = _Practice(patience=practice.patience, margin=practice.margin, aim=goal["aim"], weight=goal["weight"],
                         floor=goal["floor"], even=goal["even"], parts=goal["parts"], any_right=goal["any_right"])
    losses, completed = array("d", bytes(8 * epochs)), array("Q", (0,))

    gpu = network._gpu
    assert gpu is not None  # a network on the CPU learns by the backend's own calls

    def call(place: tuple[object, ...], message: tuple[object, ...]) -> int:
        def taken(cancelled: Cancellation | None) -> int:
            return _practise()(*place, byref(rule), byref(block), byref(settings), *_frames(goal["precision"]),
                               *_frames(inputs), *_frames(targets), *_reals(losses), *lent(completed, c_uint64, "Q"),
                               *message, flag(cancelled))
        return watched(gpu, epochs * max(len(inputs) // (first.batch * first.inputs), 1), False, taken)

    return None if lent_out(network, call) else losses[:completed[0]]

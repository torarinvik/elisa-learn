"""The structs by which the library reads an objective, as `elisa_learn_objectives.elisa` describes them."""

from __future__ import annotations

from ctypes import CFUNCTYPE, Structure, c_double, c_float, c_size_t, c_uint32, c_uint64, c_void_p
from enum import IntEnum
from random import Random
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .._types import Seed


class Kind(IntEnum):
    """What an objective aims at, as the library numbers it. An objective of the caller's own is 0."""

    OWN = 0
    SQUARED = 1
    NORMAL = 2
    MIXTURE = 3
    CHOICE = 4
    YES_NO = 5
    QUANTILES = 6
    SPARSITY = 7
    FLOOR = 8
    DECORRELATION = 9
    INVARIANCE = 10
    DISTANCE = 11
    COSINE = 12
    TRIPLET = 13
    RECOGNITION = 14
    CONSEQUENCES = 15
    LOCAL = 16


class LocalWishes(Structure):
    """`ElisaLearnLocalWishes`."""

    _fields_ = [*((name, c_size_t) for name in ("mean", "variance", "lateral")),
                *((name, c_uint64) for name in ("width", "lateral_length", "group")),
                *((name, c_double) for name in ("rate", "floor", "spread", "decorrelate", "target", "homeostasis", "sparse"))]


class Record(Structure):
    """`ElisaLearnObjective`. Addresses are numbers here, which only a call fills in, so that a record can be copied."""

    _fields_ = [("kind", c_uint32), ("any_right", c_uint32), ("weight", c_double), ("size", c_uint64), ("seed", c_uint32),
                ("turn", c_uint32), *((name, c_float) for name in ("floor", "even", "knee", "margin", "temperature", "gamma")),
                ("precision", c_size_t), ("precision_length", c_uint64), ("kept", c_size_t)]


# What rates can be compared with, by the names that callers give it, in the order in which the library takes them.
INPUTS: Final = ("targets", "precision", "answers", "alike", "following", "rewards")


# What the library calls for an objective of the caller's own.
ASKED: Final = CFUNCTYPE(c_double, c_void_p, c_uint64, c_void_p, c_uint64, c_uint64, c_double, c_void_p)


class OwnObjectives(Structure):
    """`ElisaLearnOwnObjectives`."""

    _fields_ = [("context", c_void_p), ("add", ASKED)]


def seed_of(seed: Seed) -> int:
    """The 32 bits that start the library's generator, from a whole number or from anything else Python takes as a seed."""
    return seed & 0xFFFFFFFF if isinstance(seed, int) else Random(seed).getrandbits(32)

"""A dense network kept, trained and saved by Elisa Learn's C library."""

from __future__ import annotations

import ctypes
import os
from array import array
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
)
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

from .. import _library_binding
from .._layers import _ACTIVATIONS

if TYPE_CHECKING:
    from collections.abc import Buffer, Collection, Sequence

    from .._library_binding import Cancellation

_CANCELLED: Final = 5
_DIVERGED: Final = 12
# What each way to descend keeps for every weight, as the library counts it.
_MOMENTS: Final = {"sgd": 0, "momentum": 1, "adam": 2}
# What a layer may have besides its weights, as the library adds it up.
EXTRAS: Final = {"tau_m": 1, "tau_r": 2, "backward_weights": 4, "plasticity": 8, "learns_time_constants": 16}
# A layer's parts, as the library numbers them.
PARTS: Final = ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback", "error_slope", "time_state",
                "eta_scale", "tau_m", "tau_r", "backward_weights", "aligned_weights", "plasticity", "time_moments",
                "velocity", "second_moment")


class Rule(Structure):
    """`ElisaLearnNetworkRule`."""

    _fields_ = [*((name, c_double) for name in ("dt", "tau_m", "tau_r", "eta", "weight_decay", "momentum",
                                                "second_decay", "epsilon", "eta_backward", "noise", "noise_rate", "noise_decay",
                                                "time_rate")),
                *((name, c_uint32) for name in ("nesterov", "adam", "threads", "noise_seed"))]


class Plan(Structure):
    """`ElisaLearnFitPlan`."""

    _fields_ = [("margin", c_double),
                *((name, c_uint64) for name in ("chunk", "copies", "hold", "seed", "patience")),
                *((name, c_uint32) for name in ("shuffled", "rested", "restored", "reserved"))]


_COUNTS = (POINTER(c_uint64), c_size_t)
_CELLS = (POINTER(c_float), c_size_t)
_REALS = (POINTER(c_double), c_size_t)
_NETWORK = (*_COUNTS, *_CELLS)
# The parameters of each function that answers a status, as elisa_learn_networks.h declares them.
SIGNATURES: Final = {
    "describe": (*_COUNTS, c_uint64, *_COUNTS, *_COUNTS, *_COUNTS, c_uint64),
    "place": (*_COUNTS, c_uint64, c_uint64, *_COUNTS),
    "begin": (*_NETWORK, c_uint64),
    "rest": _NETWORK,
    "train": (*_NETWORK, POINTER(Rule), *_CELLS, *_CELLS, *_REALS),
    "fit": (*_NETWORK, POINTER(Rule), POINTER(Plan), *_REALS, *_CELLS, *_CELLS, *_CELLS, *_CELLS, *_REALS, *_REALS,
            *_REALS, *_COUNTS, POINTER(c_uint32)),
    "evaluate": (*_NETWORK, POINTER(Rule), *_CELLS, *_CELLS, *_REALS),
    "predict": (*_NETWORK, POINTER(Rule), *_CELLS, *_CELLS),
    "save": (*_NETWORK, c_char_p),
    "saved": (c_char_p, *_COUNTS, *_COUNTS),
    "load": (*_NETWORK, c_char_p),
}


class NetworkError(ValueError):
    """The network refused a call. `status` is the C interface's number for the reason."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class FitStopped(NetworkError):
    """A fit was cancelled or diverged. `fitted` holds the passes it finished."""

    def __init__(self, status: int, message: str, fitted: Fitted) -> None:
        super().__init__(status, message)
        self.fitted = fitted


@dataclass(frozen=True)
class Fitted:
    """Each pass's mean loss, its loss on held-out frames where there were any, its seconds, and the best pass."""

    losses: array[float]
    validation: array[float]
    seconds: array[float]
    best_epoch: int | None


@lru_cache(maxsize=1)
def _functions() -> dict[str, Any]:
    return _library_binding.functions("network_", SIGNATURES, c_int32)


@lru_cache(maxsize=1)
def _sizes() -> dict[str, Any]:
    return _library_binding.functions("network_", {"counts": (c_uint64,), "cells": _COUNTS}, c_uint64)


def _call(name: str, *arguments: object) -> None:
    status = _functions()[name](*arguments)
    if status:
        raise NetworkError(status, _library_binding.explained(status))


def _frames(values: Buffer) -> tuple[Any, int]:
    return _library_binding.lent(values, c_float, "f")


def _reals(values: Buffer) -> tuple[Any, int]:
    return _library_binding.lent(values, c_double, "d")


def _numbers(values: Sequence[int]) -> tuple[Any, int]:
    return (c_uint64 * len(values))(*values), len(values)


class DenseNetwork:
    """Layers of neurons on the CPU, trained by exact online credit.

    `widths` lists the inputs and then each layer's neurons, and `activations`
    names one activation per layer. `extras`, where given, names what each
    layer has besides its weights: its own "tau_m" and "tau_r",
    "backward_weights", "plasticity" and, with both time constants,
    "learns_time_constants". `part` reads and writes them. The weights are drawn from `seed`, as
    `MultilayerGLE.from_widths` draws them. `optimizer` is "sgd", "momentum" or
    "adam", and decides what the network keeps beside each weight.

    Frames are contiguous float32 buffers of one step after another, each a
    batch of rows. The state is two arrays this object owns. Everything else
    happens in the library, which releases the interpreter while it works. Use
    one network from one thread at a time.
    """

    def __init__(self, batch: int, widths: Sequence[int], activations: Sequence[str], *, seed: int = 0,
                 optimizer: str = "sgd", extras: Sequence[Collection[str]] | None = None) -> None:
        if optimizer not in _MOMENTS:
            raise ValueError(f"unknown optimizer {optimizer!r}; choose one of {', '.join(_MOMENTS)}")
        unknown = [name for name in activations if name not in _ACTIVATIONS]
        if unknown:
            raise ValueError(f"unknown activation {unknown[0]!r}; choose one of {', '.join(_ACTIVATIONS)}")
        if min(batch, seed, *widths) < 0:
            raise ValueError("a network's dimensions and seed are not negative")
        given = [()] * len(activations) if extras is None else extras
        strange = [name for names in given for name in names if name not in EXTRAS]
        if strange:
            raise ValueError(f"unknown extra {strange[0]!r}; choose from {', '.join(EXTRAS)}")
        self._describe(batch, widths, activations, given, _MOMENTS[optimizer])
        _call("begin", *self._network, seed)

    def _describe(self, batch: int, widths: Sequence[int], activations: Sequence[str],
                  extras: Sequence[Collection[str]], moments: int) -> None:
        self._counts = array("Q", bytes(8 * _sizes()["counts"](len(activations))))
        kinds = [_ACTIVATIONS.index(name) for name in activations]
        sums = [sum(EXTRAS[name] for name in set(names)) for names in extras]
        _call("describe", *self._lent_counts(), batch, *_numbers(widths), *_numbers(kinds), *_numbers(sums), moments)
        self._lend(_sizes()["cells"](*self._lent_counts()))

    @classmethod
    def _described(cls, batch: int, widths: Sequence[int], activations: Sequence[str],
                   extras: Sequence[Collection[str]], moments: int) -> DenseNetwork:
        """A network at rest whose weights are zero until its caller fills them in."""
        network = cls.__new__(cls)
        network._describe(batch, widths, activations, extras, moments)
        return network

    def _lent_counts(self) -> tuple[Any, int]:
        address, length = self._counts.buffer_info()
        return ctypes.cast(address, POINTER(c_uint64)), length

    def _lend(self, cells: int) -> None:
        self._cells = array("f", bytes(4 * cells))
        address, _ = self._cells.buffer_info()
        self._network = (*self._lent_counts(), ctypes.cast(address, POINTER(c_float)), cells)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> DenseNetwork:
        """The network a checkpoint holds, whichever language saved it."""
        name = os.fsencode(path)
        layers, cells = c_uint64(), c_uint64()
        _call("saved", name, byref(layers), 1, byref(cells), 1)
        network = cls.__new__(cls)
        network._counts = array("Q", bytes(8 * _sizes()["counts"](layers.value)))
        network._lend(cells.value)
        _call("load", *network._network, name)
        return network

    def save(self, path: str | os.PathLike[str]) -> None:
        """Replace the file at `path` in one step with this network's checkpoint."""
        _call("save", *self._network, os.fsencode(path))

    @property
    def batch(self) -> int:
        return self._counts[0]

    @property
    def steps(self) -> int:
        """How many steps the network has been trained for."""
        return self._counts[2]

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(self._counts[5:6 + self._counts[1]])

    @property
    def activations(self) -> tuple[str, ...]:
        return tuple(_ACTIVATIONS[number] for number in self._counts[6 + self._counts[1]:6 + 2 * self._counts[1]])

    def part(self, layer: int, name: str) -> memoryview:
        """The live float32 values of a layer's part, which is empty where the layer has none.

        The parts are those of `DenseGLE`, among them "weights", "bias", "eta_scale" (one value), "tau_m", "tau_r",
        "backward_weights", "aligned_weights" and "plasticity". Write to them between calls.
        """
        found = (c_uint64 * 2)()
        _call("place", *self._lent_counts(), range(self._counts[1])[layer], PARTS.index(name), found, 2)
        return memoryview(self._cells)[found[0]:found[0] + found[1]]

    def _rule(self, dt: float, tau_m: float, tau_r: float, eta: float = 0.0, weight_decay: float = 0.0,
              momentum: float | None = None, nesterov: bool = False, second_decay: float = 0.999,
              epsilon: float = 1e-8, eta_backward: float = 0.0, pal_noise: float = 0.0, pal_rate: float = 0.0,
              pal_decay: float | None = None, pal_seed: int = 0, eta_tau: float = 0.0,
              threads: int | None = None) -> Any:
        """How the network integrates and learns. `momentum` is 0.9 by default where the network keeps moments."""
        moments = self._counts[4]
        carried = (0.9 if moments else 0.0) if momentum is None else momentum
        workers = max(os.cpu_count() or 1, 1) if threads is None else threads
        decay = pal_noise * pal_noise if pal_decay is None else pal_decay
        return byref(Rule(dt, tau_m, tau_r, eta, weight_decay, carried, second_decay, epsilon, eta_backward, pal_noise,
                          pal_rate, decay, eta_tau, nesterov, moments == 2, workers, pal_seed))

    def rest(self) -> None:
        """Start a new trajectory with the weights as they are."""
        _call("rest", *self._network)

    def train(self, inputs: Buffer, targets: Buffer, **rule: Any) -> float:
        """Learn from every step in turn and return the mean squared error before each step's update.

        dt, tau_m, tau_r and eta are required. weight_decay, momentum, nesterov, second_decay, epsilon, threads,
        eta_backward, the pal_ settings and eta_tau are optional, and mean what they do in `MultilayerGLE.train`.
        """
        loss = c_double()
        _call("train", *self._network, self._rule(**rule), *_frames(inputs), *_frames(targets), byref(loss), 1)
        return loss.value

    def evaluate(self, inputs: Buffer, targets: Buffer, **rule: Any) -> float:
        """The mean squared error from rest. The network stays as it is."""
        loss = c_double()
        _call("evaluate", *self._network, self._rule(**rule), *_frames(inputs), *_frames(targets), byref(loss), 1)
        return loss.value

    def predict(self, inputs: Buffer, **rule: Any) -> memoryview:
        """The last layer's rates from rest, of shape (steps, batch, outputs). The network stays as it is."""
        lent, count = _frames(inputs)
        widths = self.widths
        steps = count // (self.batch * widths[0])
        rates = array("f", bytes(4 * steps * self.batch * widths[-1]))
        _call("predict", *self._network, self._rule(**rule), lent, count, *_frames(rates))
        return memoryview(rates).cast("B").cast("f", (steps, self.batch, widths[-1]))

    def fit(self, inputs: Buffer, targets: Buffer, *, rates: Sequence[float],
            validation: tuple[Buffer, Buffer] | None = None, patience: int = 0, min_delta: float = 0.0,
            restore_best: bool = False, chunk_steps: int = 0, repeat: int = 1, shuffle: bool = False, hold: int = 1,
            seed: int = 0, reset_each_epoch: bool = True, cancelled: Cancellation | None = None,
            **rule: Any) -> Fitted:
        """Take one pass over the frames for each of `rates`, the passes' learning rates, in one call.

        The other settings mean what they do in `MultilayerGLE.fit`, and the losses are the same. chunk_steps is
        how often a cancellation is looked for, and zero takes a pass whole. A fit that is cancelled or diverges
        raises FitStopped.
        """
        if min(patience, chunk_steps, repeat, hold, seed) < 0:
            raise ValueError("patience, chunk_steps, repeat, hold and seed are not negative")
        losses, passes = array("d", bytes(8 * len(rates))), (c_uint64 * 2)()
        held = array("d", bytes(8 * len(rates) if validation else 0))
        seconds = array("d", losses)
        held_inputs, held_targets = (array("f"), array("f")) if validation is None else validation
        plan = Plan(min_delta, chunk_steps, repeat, hold, seed, patience, shuffle, reset_each_epoch, restore_best)
        status = _functions()["fit"](*self._network, self._rule(**rule), byref(plan), *_reals(array("d", rates)),
                                     *_frames(inputs), *_frames(targets), *_frames(held_inputs), *_frames(held_targets),
                                     *_reals(losses), *_reals(held), *_reals(seconds), passes, 2, _library_binding.flag(cancelled))
        taken = passes[0]
        fitted = Fitted(losses[:taken], held[:taken], seconds[:taken], passes[1] - 1 if passes[1] else None)
        if status in (_CANCELLED, _DIVERGED):
            raise FitStopped(status, _library_binding.explained(status), fitted)
        if status:
            raise NetworkError(status, _library_binding.explained(status))
        return fitted

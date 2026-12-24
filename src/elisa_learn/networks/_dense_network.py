"""A dense network kept, trained and saved by Elisa Learn's C library."""

from __future__ import annotations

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
    c_int64,
    c_size_t,
    c_uint8,
    c_uint32,
    c_uint64,
    create_string_buffer,
)
from dataclasses import dataclass
from functools import cached_property, lru_cache
from operator import index
from typing import TYPE_CHECKING, Any, Final, Generic, TypeVar

from .. import _library_binding
from .._layers import _ACTIVATIONS, _shuffle_words
from ._observed_fit import FitArrays, Observation, Observer

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from ctypes import Array, c_char, _CArgObject

    from typing_extensions import Buffer, Self, Unpack

    from .._library_binding import Cancellation
    from .._types import Activation, Borrowed, LibraryRule

# What a pass's loss is: one number, or one for each network of a population.
Loss = TypeVar("Loss")

_CANCELLED: Final = 5
_STORAGE: Final = 6
_DIVERGED: Final = 12
_DEVICE: Final = 21
# A seed of this size or more has bits that `ElisaLearnFitPlan` has no room for.
WIDE_SEED: Final = 2**64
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


class Chunk(Structure):
    """`ElisaLearnNetworkChunk`."""

    _fields_ = [(name, c_uint32) for name in ("supervised", "recorded", "vectorized")]


class Plan(Structure):
    """`ElisaLearnFitPlan`."""

    _fields_ = [("margin", c_double),
                *((name, c_uint64) for name in ("chunk", "copies", "hold", "seed", "patience")),
                *((name, c_uint32) for name in ("shuffled", "rested", "restored", "below"))]


class Trial(Structure):
    """`ElisaLearnNetworkTrial`."""

    _fields_ = [("onward", c_uint32), ("reserved", c_uint32), ("copies", c_uint64)]


class FitPlace(Structure):
    """`ElisaLearnFitPlace`: what a fit's rule and plan cannot say."""

    _fields_ = [*((name, c_uint64) for name in ("device", "library", "trainer", "layout", "state", "block")),
                ("seconds", c_double), ("seed_above", POINTER(c_uint32)), ("seed_words", c_uint64), ("vectorized", c_uint32)]


_COUNTS = (POINTER(c_uint64), c_size_t)
_CELLS = (POINTER(c_float), c_size_t)
_REALS = (POINTER(c_double), c_size_t)
_NETWORK = (*_COUNTS, *_CELLS)
# What a fit with an observer takes besides where it happens and what cancels it.
_OBSERVED = (*_NETWORK, POINTER(Rule), POINTER(Plan), POINTER(Observer), *_REALS, *_CELLS, *_CELLS, *_CELLS, *_CELLS, *_CELLS,
             POINTER(c_int64), c_size_t, *_REALS, *_REALS, *_REALS, *_REALS, *_REALS, *_COUNTS, *_COUNTS, *_CELLS)
# Room for the words of a device that refuses, and what cancels a fit.
_ENDS = (c_char_p, c_size_t, POINTER(c_uint32))
# The parameters of each function that answers a status, as elisa_learn_networks.h declares them.
SIGNATURES: Final = {
    "describe": (*_COUNTS, c_uint64, *_COUNTS, *_COUNTS, *_COUNTS, c_uint64),
    "place": (*_COUNTS, c_uint64, c_uint64, *_COUNTS),
    "begin": (*_NETWORK, c_uint64),
    "rest": _NETWORK,
    "train": (*_NETWORK, POINTER(Rule), *_CELLS, *_CELLS, *_REALS),
    "fit": (*_NETWORK, POINTER(Rule), POINTER(Plan), *_REALS, *_CELLS, *_CELLS, *_CELLS, *_CELLS, *_REALS, *_REALS,
            *_REALS, *_COUNTS, POINTER(c_uint32)),
    "fit_observed": (*_OBSERVED, POINTER(c_uint32)),
    "fit_observed_on": (*_OBSERVED, POINTER(FitPlace), POINTER(c_uint32), c_size_t, *_ENDS),
    "evaluate": (*_NETWORK, POINTER(Rule), *_CELLS, *_CELLS, *_REALS),
    "predict": (*_NETWORK, POINTER(Rule), *_CELLS, *_CELLS),
    "answer": (*_NETWORK, POINTER(Rule), POINTER(Trial), *_CELLS, *_CELLS),
    "judge": (*_NETWORK, POINTER(Rule), POINTER(Trial), *_CELLS, *_CELLS, *_REALS),
    "table": (*_COUNTS, POINTER(c_uint8), c_size_t, *_COUNTS),
    "save": (*_NETWORK, c_char_p),
    "saved": (c_char_p, *_COUNTS, *_COUNTS),
    "saved_sizes": (c_char_p, *_COUNTS, *_COUNTS),
    "load": (*_NETWORK, c_char_p),
}


# What a fit on the copy of a network that lies on a GPU takes, by the copy's number.
ON_A_COPY: Final = (c_uint64, *_OBSERVED[len(_NETWORK):], POINTER(FitPlace), *_ENDS)


class NetworkError(ValueError):
    """The network refused a call. `status` is the C interface's number for the reason."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class FitStopped(NetworkError):
    """A fit was cancelled or diverged. `fitted` holds the passes it finished."""

    def __init__(self, status: int, message: str, fitted: Fitted[Any]) -> None:
        super().__init__(status, message)
        self.fitted = fitted


@dataclass(frozen=True)
class Fitted(Generic[Loss]):
    """Each pass's mean loss, its loss on held-out frames and its score where there were any, its seconds, and the best
    pass.

    A population's losses hold one number per network.
    """

    losses: Sequence[Loss]
    validation: Sequence[Loss]
    seconds: array[float]
    best_epoch: int | None
    scores: Sequence[Loss] = ()


@dataclass(frozen=True)
class Companions:
    """Networks of the same population that learn elsewhere, for a fit that all of them take together.

    `everyone` counts the networks in all places, and every loss of the fit then covers them all. `fit` takes the
    arguments of the library's own, whose types are `SIGNATURES["fit"]`, and answers a status that `explained` puts
    into words.
    """

    everyone: int
    fit: Callable[..., int]
    explained: Callable[[int], str]


class Elsewhere:
    """The copy of a fit's networks on a GPU, by its number, or zero where the fit stays on the CPU.

    A copy can take the phases of its steps apart and time them. Either may say more than its rule and plan have room for.
    """
    place: FitPlace
    message: Array[c_char]

    def __init__(self, copy: int = 0, timed: bool = False) -> None:
        self.copy, self.timed, self.place, self.message = copy, timed, FitPlace(), create_string_buffer(1024)

    def tell(self, seed: int, vectorized: bool) -> None:
        """Say how to sum, and the bits of the size of `seed` above the lowest 64."""
        above = _shuffle_words(abs(seed) // WIDE_SEED)
        self.place.seed_above, self.place.seed_words = _library_binding.lent(above, c_uint32, "I")
        self.place.vectorized = vectorized

    def lent(self) -> tuple[object, ...]:
        """The place and the room for a refusal, as the library takes them."""
        return byref(self.place), self.message, len(self.message)


@lru_cache(maxsize=1)
def _functions() -> dict[str, Callable[..., int]]:
    return _library_binding.functions("network_", SIGNATURES, c_int32)


@lru_cache(maxsize=1)
def _sizes() -> dict[str, Callable[..., int]]:
    return _library_binding.functions("network_", {"counts": (c_uint64,), "cells": _COUNTS}, c_uint64)


@lru_cache(maxsize=1)
def _on_a_copy() -> dict[str, Callable[..., int]]:
    return _library_binding.functions("device_network_", {"fit": ON_A_COPY, "fit_timed": ON_A_COPY}, c_int32)


def _observed(elsewhere: Elsewhere, *given: object) -> int:
    """The library's fit of the networks on their copy on a GPU, or of those in the arrays where there is none."""
    if elsewhere.copy:
        return _on_a_copy()["fit_timed" if elsewhere.timed else "fit"](elsewhere.copy, *given[len(_NETWORK):])
    *asked, message, room, stop = given
    return _functions()["fit_observed_on"](*asked, None, 0, message, room, stop)


def _call(name: str, *arguments: object) -> None:
    status = _functions()[name](*arguments)
    if status:
        raise NetworkError(status, _library_binding.explained(status))


def _frames(values: Buffer) -> tuple[Borrowed, int]:
    return _library_binding.lent(values, c_float, "f")


def _reals(values: Buffer) -> tuple[Borrowed, int]:
    return _library_binding.lent(values, c_double, "d")


def _numbers(values: Sequence[int]) -> tuple[Borrowed, int]:
    return (c_uint64 * len(values))(*values), len(values)


def described_counts(batch: int, widths: Sequence[int], kinds: Sequence[int], extras: Sequence[int] | None = None,
                     moments: int = 0) -> array[int]:
    """The counts that describe networks of these widths, whose layers have the activations numbered `kinds`."""
    counts = array("Q", bytes(8 * _sizes()["counts"](len(kinds))))
    _call("describe", *_library_binding.lent(counts, c_uint64, "Q"), batch, *_numbers(widths), *_numbers(kinds),
          *_numbers([0] * len(kinds) if extras is None else extras), moments)
    return counts


@lru_cache(maxsize=128)
def _description(batch: int, widths: tuple[int, ...], kinds: tuple[int, ...], extras: tuple[int, ...],
                 moments: int) -> tuple[bytes, int, dict[tuple[int, str], tuple[int, int]]]:
    """The counts of networks of one shape, how many cells one has, and where its parts lie, as they are asked for."""
    counts = described_counts(batch, widths, kinds, extras, moments)
    return counts.tobytes(), _sizes()["cells"](*_library_binding.lent(counts, c_uint64, "Q")), {}


def taken_by(counts: Sequence[int], network: int) -> tuple[int, int]:
    """The steps and the Adam steps that one of the networks with these counts has taken."""
    shared = 6 + 3 * counts[1]
    first = 2 if len(counts) == shared else shared + 2 * network
    return counts[first], counts[first + 1]


class NetworkArrays(Generic[Loss]):
    """The counts and cells of networks of one shape, and the library's calls on them."""

    # Where each part of a layer lies in the first network, once it has been asked for.
    _places: dict[tuple[int, str], tuple[int, int]]

    def _started(self, count: int, batch: int, widths: Sequence[int], activations: Sequence[str], seed: int,
                 optimizer: str, extras: Sequence[Collection[str]] | None) -> None:
        """Describe `count` networks and draw their weights."""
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
        self._describe(count, batch, widths, activations, given, _MOMENTS[optimizer])
        _call("begin", *self._network, seed)

    def _describe(self, count: int, batch: int, widths: Sequence[int], activations: Sequence[str],
                  extras: Sequence[Collection[str]], moments: int) -> None:
        counts, cells, self._places = _description(
            index(batch), tuple(map(index, widths)), tuple(_ACTIVATIONS.index(name) for name in activations),
            tuple(sum(EXTRAS[name] for name in set(names)) for names in extras), moments)
        self._counts, self._networks = array("Q", counts), count
        self._keep_in(self._counts, array("f", bytes(4 * count * cells)))

    @classmethod
    def _described(cls, count: int, batch: int, widths: Sequence[int], activations: Sequence[str],
                   extras: Sequence[Collection[str]], moments: int) -> Self:
        """Networks at rest whose weights are zero until their caller fills them in."""
        network = cls.__new__(cls)
        network._describe(count, batch, widths, activations, extras, moments)
        return network

    @classmethod
    def lying_in(cls, counts: array[int] | memoryview[int], cells: array[float] | memoryview[float]) -> Self:
        """Networks whose state these arrays hold and keep."""
        network = cls.__new__(cls)
        network._places = {}
        network._keep_in(counts, cells)
        return network

    def _lent_counts(self) -> tuple[Borrowed, int]:
        """The counts that say what the networks consist of."""
        return _library_binding.lent(memoryview(self._counts)[:6 + 3 * self._counts[1]], c_uint64, "Q")

    def _keep_in(self, counts: array[int] | memoryview[int], cells: array[float] | memoryview[float]) -> None:
        """Keep the state in these arrays, or in parts of a team's, from now on."""
        self._counts, self._cells = counts, cells
        self._network = (*_library_binding.lent(counts, c_uint64, "Q"), *_library_binding.lent(cells, c_float, "f"))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """What a checkpoint holds, whichever language saved it."""
        name = os.fsencode(path)
        counts, cells = c_uint64(), c_uint64()
        _call("saved_sizes", name, byref(counts), 1, byref(cells), 1)
        network = cls.__new__(cls)
        network._counts = array("Q", bytes(8 * counts.value))
        network._places = {}
        network._keep_in(network._counts, array("f", bytes(4 * cells.value)))
        _call("load", *network._network, name)
        return network

    def save(self, path: str | os.PathLike[str]) -> None:
        """Replace the file at `path` in one step with a checkpoint."""
        _call("save", *self._network, os.fsencode(path))

    @property
    def batch(self) -> int:
        return self._counts[0]

    def _taken_by(self, network: int) -> tuple[int, int]:
        """The steps and the Adam steps that one of the networks has taken."""
        return taken_by(self._counts, network)

    @property
    def steps(self) -> int:
        """How many steps of training there have been."""
        return self._counts[2]

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(self._counts[5:6 + self._counts[1]])

    @property
    def activations(self) -> tuple[Activation, ...]:
        return tuple(_ACTIVATIONS[number] for number in self._counts[6 + self._counts[1]:6 + 2 * self._counts[1]])

    @cached_property
    def _networks(self) -> int:
        return len(self._cells) // _sizes()["cells"](*self._lent_counts())

    def _part(self, network: int, layer: int, name: str) -> memoryview[float]:
        """The live float32 values of a layer's part in one of the networks."""
        first, length = self._places.get((layer, name)) or self._place(layer, name)
        networks = self._networks
        first += range(networks)[network] * (len(self._cells) // networks)
        return memoryview(self._cells)[first:first + length]  # type: ignore[return-value]  # its cells are FP32

    def _place(self, layer: int, name: str) -> tuple[int, int]:
        found = (c_uint64 * 2)()
        _call("place", *self._lent_counts(), range(self._counts[1])[layer], PARTS.index(name), found, 2)
        self._places[layer, name] = found[0], found[1]
        return found[0], found[1]

    def _entries(self, losses: array[float], networks: int) -> Sequence[Loss]:
        """The losses of successive passes or calls of `networks` networks, each as this class reports one."""
        raise NotImplementedError

    def _rule(self, dt: float, tau_m: float, tau_r: float, eta: float = 0.0, weight_decay: float = 0.0,
              momentum: float | None = None, nesterov: bool = False, second_decay: float = 0.999, epsilon: float = 1e-8,
              eta_backward: float = 0.0, pal_noise: float = 0.0, pal_rate: float = 0.0, pal_decay: float | None = None,
              pal_seed: int = 0, eta_tau: float = 0.0, threads: int | None = None, adam: bool | None = None) -> _CArgObject:
        """How to integrate and learn. By default `momentum` is 0.9 where moments are kept, and Adam takes both of them."""
        moments = self._counts[4]
        carried = (0.9 if moments else 0.0) if momentum is None else momentum
        workers = max(os.cpu_count() or 1, 1) if threads is None else threads
        decay = pal_noise * pal_noise if pal_decay is None else pal_decay
        return byref(Rule(dt, tau_m, tau_r, eta, weight_decay, carried, second_decay, epsilon, eta_backward, pal_noise,
                          pal_rate, decay, eta_tau, nesterov, moments == 2 if adam is None else adam, workers, pal_seed))

    def table(self) -> str:
        """The layers' widths, activations and trained parameters, a line for each, and their total."""
        length = array("Q", (0,))
        found = _library_binding.lent(length, c_uint64, "Q")
        _call("table", *self._lent_counts(), None, 0, *found)
        text = (c_uint8 * length[0])()
        _call("table", *self._lent_counts(), text, length[0], *found)
        return bytes(text).decode()

    def rest(self) -> None:
        """Start a new trajectory with the weights as they are."""
        _call("rest", *self._network)

    def _measured(self, name: str, inputs: Buffer, targets: Buffer, rule: LibraryRule, *trial: _CArgObject) -> Loss:
        losses = array("d", bytes(8 * self._networks))
        _call(name, *self._network, self._rule(**rule), *trial, *_frames(inputs), *_frames(targets), *_reals(losses))
        return self._entries(losses, self._networks)[0]

    def judged(self, inputs: Buffer, targets: Buffer, onward: bool, repeat: int, **rule: Unpack[LibraryRule]) -> Loss:
        """The mean squared error from rest or `onward` from here, with frames that last `repeat` steps. Nothing changes."""
        return self._measured("judge", inputs, targets, rule, byref(Trial(onward, 0, repeat)))

    def train(self, inputs: Buffer, targets: Buffer, **rule: Unpack[LibraryRule]) -> Loss:
        """Learn from every step in turn and return the mean squared error before each step's update.

        dt, tau_m, tau_r and eta are required. weight_decay, momentum, nesterov, second_decay, epsilon, threads,
        eta_backward, the pal_ settings and eta_tau are optional, and mean what they do in `MultilayerGLE.train`.
        """
        return self._measured("train", inputs, targets, rule)

    def evaluate(self, inputs: Buffer, targets: Buffer, **rule: Unpack[LibraryRule]) -> Loss:
        """The mean squared error from rest. Nothing changes."""
        return self._measured("evaluate", inputs, targets, rule)

    def answers(self, inputs: Buffer, onward: bool = False, repeat: int = 1,
                **rule: Unpack[LibraryRule]) -> memoryview[float]:
        """The last layer's rates, of shape (networks, steps, batch, outputs), as `judged` runs the networks."""
        lent, count = _frames(inputs)
        networks, widths = self._networks, self.widths
        steps = count // (networks * self.batch * widths[0]) * repeat
        rates = array("f", bytes(4 * networks * steps * self.batch * widths[-1]))
        _call("answer", *self._network, self._rule(**rule), byref(Trial(onward, 0, repeat)), lent, count, *_frames(rates))
        return memoryview(rates).cast("B").cast("f", (networks, steps, self.batch, widths[-1]))

    def fit(self, inputs: Buffer, targets: Buffer, *, rates: Sequence[float],
            validation: tuple[Buffer, Buffer] | None = None, patience: int = 0, min_delta: float = 0.0,
            restore_best: bool = False, chunk_steps: int = 0, repeat: int = 1, shuffle: bool = False, hold: int = 1,
            seed: int = 0, reset_each_epoch: bool = True, cancelled: Cancellation | None = None,
            companions: Companions | None = None, observation: Observation | None = None,
            elsewhere: Elsewhere | None = None, vectorized: bool = False, **rule: Unpack[LibraryRule]) -> Fitted[Loss]:
        """Take one pass over the frames for each of `rates`, the passes' learning rates, in one call.

        The other settings mean what they do in `MultilayerGLE.fit`, and the losses are the same. chunk_steps is
        how often a cancellation is looked for, and zero takes a pass whole. A fit that is cancelled or diverges
        raises FitStopped. With `companions`, networks elsewhere take the same passes. An `observation` says what
        happens between the passes, for networks that are all here. `elsewhere` names the networks' copy on a GPU to
        take the passes on. `vectorized` sums as it does in `MultilayerGLE.train`.
        """
        if min(patience, chunk_steps, repeat, hold) < 0:
            raise ValueError("patience, chunk_steps, repeat and hold are not negative")
        if vectorized or abs(seed) >= WIDE_SEED:
            if companions is not None:
                raise ValueError("a fit in several places takes seeds of at most 64 bits, and sums in order")
            elsewhere = Elsewhere() if elsewhere is None else elsewhere
        if elsewhere is not None:
            elsewhere.tell(seed, vectorized)
            observation = Observation() if observation is None else observation
        if companions is None:
            companions = Companions(self._networks, _functions()["fit"], _library_binding.explained)
        elif observation is not None:
            raise ValueError("a fit in several places has no observation")
        networks = companions.everyone
        losses = array("d", bytes(8 * networks * len(rates)))
        observed = observation is not None
        kept = observed and restore_best
        arrays = FitArrays(networks, losses, losses[:] if validation else array("d"),
                           losses[:] if observed and observation.scored else array("d"), array("d", bytes(8 * len(rates))),
                           array("Q", self._counts if kept else ()), array("f", self._cells if kept else ()))
        held_inputs, held_targets = (array("f"), array("f")) if validation is None else validation
        plan = Plan(min_delta, chunk_steps, repeat, hold, abs(seed) % WIDE_SEED, patience, shuffle, reset_each_epoch,
                    restore_best, seed < 0)
        given = (*_reals(array("d", rates)), *_frames(inputs), *_frames(targets), *_frames(held_inputs),
                 *_frames(held_targets))
        record = (*_reals(arrays.seconds), arrays.passes, 2)
        stop = _library_binding.flag(cancelled)
        if observation is None:
            status = companions.fit(*self._network, self._rule(**rule), byref(plan), *given, *_reals(losses),
                                    *_reals(arrays.validation), *record, stop)
        else:
            observation.arrays, observer = arrays, observation.observer()
            scored, labels, answers = observation.examination()
            best_counts = _library_binding.lent(arrays.best_counts, c_uint64, "Q")
            asked = (*self._network, self._rule(**rule), byref(plan), byref(observer), *given, *_frames(scored), labels,
                     len(labels), answers, len(answers), *_reals(losses), *_reals(arrays.validation), *_reals(arrays.scores),
                     *record, *best_counts, *_frames(arrays.best_cells))
            status = (_functions()["fit_observed"](*asked, stop) if elsewhere is None
                      else _observed(elsewhere, *asked, *elsewhere.lent(), stop))
        if status == _DEVICE and elsewhere is not None:
            raise RuntimeError(elsewhere.message.value.decode(errors="replace"))
        if status not in (0, _CANCELLED, _DIVERGED):
            raise NetworkError(status, companions.explained(status))
        fitted = self._fitted(arrays)
        if status:
            raise FitStopped(status, companions.explained(status), fitted)
        return fitted

    def _fitted(self, arrays: FitArrays) -> Fitted[Loss]:
        """The passes taken so far."""
        taken, best = arrays.passes
        losses, validation, scores = (self._entries(values[:arrays.everyone * taken], arrays.everyone)
                                      for values in (arrays.losses, arrays.validation, arrays.scores))
        return Fitted(losses, validation, arrays.seconds[:taken], best - 1 if best else None, scores)


class DenseNetwork(NetworkArrays[float]):
    """Layers of neurons on the CPU, trained by exact online credit.

    `widths` lists the inputs and then each layer's neurons, and `activations`
    names one activation per layer. `extras`, where given, names what each
    layer has besides its weights: its own "tau_m" and "tau_r",
    "backward_weights", "plasticity" and, with both time constants,
    "learns_time_constants". `part` reads and writes them. The weights are
    drawn from `seed`, as `MultilayerGLE.from_widths` draws them. `optimizer`
    is "sgd", "momentum" or "adam", and decides what the network keeps beside
    each weight.

    Frames are contiguous float32 buffers of one step after another, each a
    batch of rows. The state is two arrays this object owns. Everything else
    happens in the library, which releases the interpreter while it works. Use
    one network from one thread at a time.
    """

    def __init__(self, batch: int, widths: Sequence[int], activations: Sequence[str], *, seed: int = 0,
                 optimizer: str = "sgd", extras: Sequence[Collection[str]] | None = None) -> None:
        self._started(1, batch, widths, activations, seed, optimizer, extras)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """The network a checkpoint holds, whichever language saved it."""
        network = super().load(path)
        if network._networks != 1:
            raise ValueError(f"the checkpoint holds a population of {network._networks} networks")
        return network

    def part(self, layer: int, name: str) -> memoryview[float]:
        """The live float32 values of a layer's part, which is empty where the layer has none.

        The parts are those of `DenseGLE`, among them "weights", "bias", "eta_scale" (one value), "tau_m", "tau_r",
        "backward_weights", "aligned_weights" and "plasticity". Write to them between calls.
        """
        return self._part(0, layer, name)

    def predict(self, inputs: Buffer, **rule: Unpack[LibraryRule]) -> memoryview[float]:
        """The last layer's rates from rest, of shape (steps, batch, outputs). The network stays as it is."""
        rates = self.answers(inputs, **rule)
        return rates.cast("B").cast("f", rates.shape[1:])  # type: ignore[index]  # every view has a shape

    def _entries(self, losses: array[float], networks: int) -> Sequence[float]:
        return losses


class DensePopulation(NetworkArrays[tuple[float, ...]]):
    """`count` networks of one shape, trained side by side on the CPU, each on frames of its own.

    The networks share nothing but the count of steps, unless each keeps
    its own as `counting_each` lets it. The library shares
    them out among threads, and the result does not depend on how many. Each
    draws its weights from seeds of its own, as `GLEPopulation.from_widths`
    does. Everything else is as in `DenseNetwork`: inputs and targets hold the
    first network's frames, then the second's, and each loss is one number per
    network. In `fit`, patience and the best pass follow the networks' mean
    loss.
    """

    def __init__(self, count: int, batch: int, widths: Sequence[int], activations: Sequence[str], *, seed: int = 0,
                 optimizer: str = "sgd", extras: Sequence[Collection[str]] | None = None) -> None:
        if count < 1:
            raise ValueError("count must be at least 1")
        self._started(count, batch, widths, activations, seed, optimizer, extras)

    def __len__(self) -> int:
        return self._networks

    @property
    def _outputs(self) -> int:
        return self.widths[-1]

    def _like(self, members: Sequence[int], moments: int) -> DensePopulation:
        """As many networks of this shape at rest, whose weights are zero until the library fills them in."""
        return DensePopulation._described(len(members), 1, self.widths, self.activations, [()] * len(self.activations), moments)

    def counting_each(self) -> DensePopulation:
        """This population with a count of the steps that each network has taken, which it then learns by."""
        self._keep_in(array("Q", [*self._counts, *([*self._counts[2:4]] * self._networks)]), self._cells)
        return self

    def part(self, network: int, layer: int, name: str) -> memoryview[float]:
        """The live float32 values of a layer's part in one network, as `DenseNetwork.part` gives them."""
        return self._part(network, layer, name)

    def predict(self, inputs: Buffer, **rule: Unpack[LibraryRule]) -> memoryview[float]:
        """The last layers' rates from rest, of shape (networks, steps, batch, outputs). Nothing changes."""
        return self.answers(inputs, **rule)

    def _entries(self, losses: array[float], networks: int) -> Sequence[tuple[float, ...]]:
        return [tuple(losses[first:first + networks]) for first in range(0, len(losses), networks)]

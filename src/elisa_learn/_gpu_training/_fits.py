"""Fits of networks on a GPU, whose passes the library takes one after another on the trainer that holds them."""

from __future__ import annotations

import os
from array import array
from contextlib import contextmanager
from ctypes import addressof
from typing import TYPE_CHECKING, Any

from .._owned import MOMENTS
from ..networks._dense_network import (
    DenseNetwork,
    DensePopulation,
    Elsewhere,
    FitPlace,
)
from ..networks._native_fit import LibraryFit, settled
from ._gpu import _FORWARD_BLOCK

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from typing_extensions import Unpack

    from .._network import MultilayerGLE
    from .._population import GLEPopulation
    from .._types import FitRule, Timing
    from ..networks._dense_network import Fitted
    from ..networks._observed_fit import Observation, Question
    from ._gpu import GPUTraining


class DeviceFit(LibraryFit):
    """The fit of a network or a population on a GPU.

    `runs` says which of the library's cells lie where in the device's state: a first cell, the first number of the
    state and a count for each run.
    """

    def __init__(self, owner: MultilayerGLE | GLEPopulation, native: DenseNetwork | DensePopulation, runs: array[int],
                 rates: list[float], rule: FitRule) -> None:
        super().__init__(owner, native, rates, rule)
        self._runs = [(runs[at], runs[at + 1], runs[at + 2]) for at in range(0, len(runs), 3)]
        gpu = self._gpu = self._held()
        block = _FORWARD_BLOCK if gpu._forwards_in_blocks and gpu.learns_blocks else 0
        self._elsewhere = Elsewhere(FitPlace(0, gpu._library._handle, gpu._handle, addressof(gpu._layout), gpu._count,
                                              block), runs)
        self._structure = self._described()

    def _held(self) -> GPUTraining:
        """The trainer that holds the owner now. A checkpoint that a program loads gives it another."""
        gpu = self._owner._gpu
        assert gpu is not None
        return gpu

    def _described(self) -> tuple[Any, ...]:
        held = self._held()
        return held.shape, held.counts[MOMENTS]

    def kept_structure(self) -> bool:
        return self._structure == self._described()

    def lend(self) -> None:
        held = self._held()
        state = held.raw_state()
        if held is not self._gpu:
            # A checkpoint was loaded, for which the network got another trainer. The fit goes on with its own.
            self._gpu.set_raw_state(state)
        cells, values = memoryview(self._native._cells), memoryview(state)
        for cell, place, count in self._runs:
            cells[cell:cell + count] = values[place:place + count]
        depth = len(self._native.activations)
        for number, layer in enumerate(self._owner._layers):
            self._native._part(number // depth, number % depth, "eta_scale")[0] = layer.eta_scale
        self._native._counts[2:4] = array("Q", (self._owner._steps, self._owner._adam_steps))
        self._current = False

    def give_back(self) -> None:
        if self._current:
            return
        owner, held = self._owner, self._held()
        cells, state = memoryview(self._native._cells), held.raw_state()
        for cell, place, count in self._runs:
            memoryview(state)[place:place + count] = cells[cell:cell + count]
        held.set_raw_state(state)
        owner._steps, owner._adam_steps = self._native._counts[2:4]
        owner._block_learner.continues = False
        self._current = True

    def taken(self, observation: Observation | None, arguments: dict[str, Any]) -> Fitted[Any]:
        gpu, place = self._gpu, self._elsewhere.place
        with gpu._lock, _open_for_watching(gpu, observation):
            gpu._check_state()
            place.seconds = gpu.seconds
            try:
                return self._native.fit(**arguments, observation=observation, elsewhere=self._elsewhere)
            except RuntimeError:
                gpu._failed = True
                raise
            finally:
                gpu.seconds, gpu.phase_seconds = place.seconds, None


@contextmanager
def _open_for_watching(gpu: GPUTraining, observation: Observation | None) -> Iterator[None]:
    """Let what watches a fit use the trainer, whose lock the fit holds at all other times."""
    watch = None if observation is None else observation.watch
    if observation is None or watch is None:
        yield
        return

    def watched(*question: Unpack[Question]) -> int:
        gpu._lock.release()
        try:
            return watch(*question)
        finally:
            gpu._lock.acquire()

    observation.watch = watched
    try:
        yield
    finally:
        observation.watch = watch


def device_fit(owner: MultilayerGLE | GLEPopulation, epochs: int, schedule: Callable[[int], float] | None, seed: int,
               steps: int, timing: Timing, settings: Mapping[str, Any], *,
               population: bool = False) -> DeviceFit | None:
    """How the library would take these passes of networks on a GPU, or None where Python has to, as `settled` says: also
    where the backend was built without passes, and where its phases are profiled."""
    gpu = owner._gpu
    assert gpu is not None  # a fit asks here only for networks on a device
    if not hasattr(gpu._library, "elisa_gpu_train_pass") or os.environ.get("ELISA_GPU_PROFILE") == "1":
        return None
    # A device takes its products in its own way whatever these say.
    settings = {name: value for name, value in settings.items() if name not in ("vectorized", "threads")}
    found = settled(owner, owner._layers, epochs, schedule, seed, steps, timing, settings)
    if found is None:
        return None
    rates, rule, moments = found
    owner._start_moments(moments)
    native = _described(DensePopulation if population else DenseNetwork, gpu)
    return DeviceFit(owner, native, _runs(gpu, native), rates, rule)


def _described(kind: type[DenseNetwork | DensePopulation], gpu: GPUTraining) -> DenseNetwork | DensePopulation:
    """Networks of the library's with all parts that those on the device learn with."""
    return kind._described(gpu.networks, *gpu.shape, gpu.counts[MOMENTS])


def _runs(gpu: GPUTraining, native: DenseNetwork | DensePopulation) -> array[int]:
    """Which cells of `native` lie where in the device's state, which has every network's cells and then some room."""
    size, stride = len(native._cells) // gpu.networks, gpu._count // gpu.networks
    return array("I", [number for network in range(gpu.networks) for number in (network * size, network * stride, size)])

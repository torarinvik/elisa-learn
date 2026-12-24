"""Fits of networks on a GPU, whose passes the library takes one after another on their copy there."""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from .._handles import RUNNING
from .._owned import MOMENTS
from ..networks._dense_network import (
    DenseNetwork,
    DensePopulation,
    Elsewhere,
    NetworkError,
)
from ..networks._native_fit import LibraryFit, settled

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .._network import MultilayerGLE
    from .._population import GLEPopulation
    from .._types import FitRule, Timing, Trained
    from ..networks._dense_network import Fitted
    from ..networks._observed_fit import Observation
    from ._gpu import GPUTraining


class DeviceFit(LibraryFit):
    """The fit of a network or a population on its copy on a GPU."""

    def __init__(self, owner: MultilayerGLE | GLEPopulation, rates: list[float], rule: FitRule, *, population: bool) -> None:
        gpu = self._gpu = self._held(owner)
        native = (DensePopulation if population else DenseNetwork).lying_in(*gpu.brought_back())
        super().__init__(owner, native, rates, rule)
        self._structure = self._described()

    @staticmethod
    def _held(owner: Trained) -> GPUTraining:
        """The copy that the owner has now. A checkpoint that a program loads gives it another."""
        gpu = owner._gpu
        assert gpu is not None
        return gpu

    def _described(self) -> tuple[Any, ...]:
        held = self._held(self._owner)
        return held.shape, held.counts[MOMENTS]

    def kept_structure(self) -> bool:
        return self._structure == self._described()

    def lend(self) -> None:
        held = self._held(self._owner)
        given = held.brought_back()
        if held is not self._gpu:
            # A checkpoint was loaded, for which the network got another copy. The fit goes on with its own.
            self._gpu.take_over(*given)
        self._current = False

    def give_back(self) -> None:
        held = self._held(self._owner)
        if not self._current and held is not self._gpu:
            held.take_over(*self._gpu.brought_back())
        self._current = True

    def taken(self, observation: Observation | None, arguments: dict[str, Any]) -> Fitted[Any]:
        gpu = self._gpu
        with gpu._lock, nullcontext() if observation is None else observation.outside(gpu._lock):
            gpu._check_state()
            place = Elsewhere(gpu._copy_number)
            try:
                return self._native.fit(**arguments, observation=observation, elsewhere=place)
            except NetworkError as error:
                if error.status != RUNNING:
                    raise
                raise RuntimeError(f"{place.message.value.decode()} is still running on these networks") from error
            finally:
                gpu.seconds, gpu.phase_seconds = gpu._report().seconds, None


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
    return DeviceFit(owner, rates, rule, population=population)

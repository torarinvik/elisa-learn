"""`MultilayerGLE.fit` in one call to the library, for the networks and settings the library knows."""

from __future__ import annotations

import threading
from array import array
from typing import TYPE_CHECKING, Any, Final

from .._arguments import (
    _alignment,
    _check_time_constants,
    _eta_scale,
    _finite_fp32,
    _step_parameters,
    _thread_count,
    _weight_keep,
)
from .._descent import _ADAM_STEP_LIMIT, _VELOCITY, _descent, _wanted_moments
from .._layers import DenseGLE
from .._library_binding import Cancellation
from ._dense_network import _DIVERGED, PARTS, DenseNetwork, FitStopped, NetworkError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from .._network import MultilayerGLE
    from ._dense_network import Fitted

# The settings of `train` the library has. A fit with any other one is taken in Python.
_SETTINGS: Final = frozenset({"weight_decay", "momentum", "nesterov", "optimizer", "betas", "epsilon", "threads",
                              "eta_backward", "pal_noise", "pal_rate", "pal_decay", "pal_seed", "eta_tau"})
_LARGEST_SEED: Final = 2**64 - 1
# Copying the state and starting a thread cost about as much as the loop in Python does over this many calls.
_FEWEST_CALLS: Final = 10


class NativeFit:
    """A copy of a network's state in the library's layout, and how the library trains it."""

    def __init__(self, network: MultilayerGLE, native: DenseNetwork, moments: tuple[str, ...], rates: list[float],
                 rule: dict[str, Any]) -> None:
        self._network, self._native, self._moments = network, native, moments
        self._rates, self._rule = rates, rule

    def _parts(self) -> Iterator[tuple[memoryview, Any]]:
        """Each buffer the network keeps, after its place among the library's cells."""
        for position, layer in enumerate(self._network._layers):
            for name in PARTS:
                place = self._native.part(position, name)
                # The scale is a number, which training leaves alone. A layer has no moments before its first step with them.
                if len(place) and name != "eta_scale" and len(getattr(layer, name)):
                    yield place, getattr(layer, name)

    def _lend(self) -> None:
        for place, values in self._parts():
            place[:] = memoryview(values)
        for position, layer in enumerate(self._network._layers):
            self._native.part(position, "eta_scale")[0] = layer.eta_scale
        self._native._counts[2:4] = array("Q", (self._network._steps, self._network._adam_steps))

    def _give_back(self) -> None:
        network, native = self._network, self._native
        # A fit stopped before its first step leaves a layer without moments as it was.
        missing = () if native.steps == network._steps else self._moments
        for layer in network._layers:
            first, second = (name in missing and not len(getattr(layer, name)) for name in ("velocity", "second_moment"))
            if first or second:
                layer._allocate_moments(len(layer.weights) + len(layer.bias), first, second)
        for place, values in self._parts():
            memoryview(values)[:] = place
        network._steps, network._adam_steps = native._counts[2], native._counts[3]
        network._block_learner.continues = False

    def run(self, inputs: Any, targets: Any, validation: tuple[Any, Any] | None, **plan: Any) -> Fitted:
        """Train, and leave the network as the last pass did, or as the best one where the plan asks for it."""
        self._lend()

        def passes(cancelled: Cancellation | None) -> Fitted:
            return self._native.fit(inputs, targets, rates=self._rates, validation=validation, cancelled=cancelled,
                                    **plan, **self._rule)

        try:
            return _interruptible(passes)
        except FitStopped as stopped:
            if stopped.status != _DIVERGED:
                raise
            losses = stopped.fitted.losses
            raise FloatingPointError(f"the loss became {losses[-1]} at epoch {len(losses) - 1}; lower eta") from None
        finally:
            self._give_back()


def _interruptible(work: Callable[[Cancellation | None], Fitted]) -> Fitted:
    """Do `work`, and cancel it when a signal such as Ctrl-C raises in the main thread meanwhile."""
    if threading.current_thread() is not threading.main_thread():
        return work(None)
    cancelled, results, errors = Cancellation(), [], []

    def worker() -> None:
        try:
            results.append(work(cancelled))
        except NetworkError as error:
            errors.append(error)

    thread = threading.Thread(target=worker, name="elisa-learn-fit")
    thread.start()
    try:
        thread.join()
    except BaseException:
        cancelled.set()
        thread.join()
        raise
    if errors:
        raise errors[0]
    return results[0]


def _extras(layer: DenseGLE) -> list[str]:
    """What the layer has besides its weights, by the library's names."""
    extras = [name for name in ("tau_m", "tau_r", "backward_weights") if getattr(layer, name) is not None]
    return extras + ["plasticity"] * (len(layer.plasticity) > 0) + ["learns_time_constants"] * layer.learns_time_constants


def native_fit(network: MultilayerGLE, epochs: int, schedule: Callable[[int], float] | None, seed: int, steps: int,
               chunk_steps: int, timing: tuple[float, float, float, float], settings: dict[str, Any]) -> NativeFit | None:
    """How the library would take these passes of `steps` steps, or None where Python has to or is as fast.

    Python also takes a fit with a setting it refuses, and so says what is wrong with it.
    """
    layers: Sequence[DenseGLE] = network._layers
    if network._gpu is not None or not settings.keys() <= _SETTINGS:
        return None
    if epochs * -(-steps // chunk_steps) < _FEWEST_CALLS:
        return None
    if any(type(layer) is not DenseGLE for layer in layers):
        return None
    if seed < 0 or seed + epochs > _LARGEST_SEED or network._adam_steps + epochs * steps > _ADAM_STEP_LIMIT:
        return None
    dt, tau_m, tau_r, eta = timing
    try:
        network._validated_state()
        rates = [eta] * epochs if schedule is None else [schedule(epoch) for epoch in range(epochs)]
        for rate in set(rates):
            _, step, _, _, fine = _step_parameters(1, dt, tau_m, tau_r, rate)
            _weight_keep(fine, settings.get("weight_decay", 0.0))
        for layer in layers:
            _check_time_constants(layer, step)
        momentum, nesterov, adam = _descent(*(settings.get(name, default) for name, default in (
            ("optimizer", "sgd"), ("momentum", 0.0), ("nesterov", False), ("betas", None), ("epsilon", None))),
            network._adam_steps)
        rule = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r, "weight_decay": settings.get("weight_decay", 0.0),
                "momentum": momentum, "nesterov": nesterov, "threads": _thread_count(settings.get("threads"))}
        alignment = _alignment(*(settings.get(name, default) for name, default in (
            ("pal_noise", 0.0), ("pal_rate", 0.0), ("pal_decay", None), ("pal_seed", 0))), network._steps)
        rule |= {"eta_backward": _finite_fp32(settings.get("eta_backward", 0.0), "eta_backward"),
                 "eta_tau": _eta_scale(settings.get("eta_tau", 0.0), "eta_tau"), "pal_noise": alignment["deviation"],
                 "pal_rate": alignment["rate"], "pal_decay": alignment["decay"], "pal_seed": alignment["seed"]}
        moments = _wanted_moments(momentum, adam)
        velocities = [len(layer.velocity) > 0 for layer in layers]
        if not moments and any(velocities):
            # Plain descent writes its steps to the velocities a layer has from before.
            if not all(velocities):
                return None
            moments = _VELOCITY
        if adam["stepping"]:
            rule |= {"second_decay": adam["second_decay"], "epsilon": adam["epsilon"]}
        native = DenseNetwork._described(layers[0].batch, [layers[0].inputs, *(layer.outputs for layer in layers)],
                                         [layer.activation for layer in layers], [_extras(layer) for layer in layers],
                                         len(moments))
    except (TypeError, ValueError, OverflowError):
        return None
    return NativeFit(network, native, moments, rates, rule)

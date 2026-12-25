"""The fits of `MultilayerGLE` and `GLEPopulation` in one call to the library, where it knows their layers and settings."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from array import array
from queue import SimpleQueue
from typing import TYPE_CHECKING, Any, Final

from .._arguments import (
    _alignment,
    _check_time_constants,
    _eta_scale,
    _finite_fp32,
    _step_parameters,
    _weight_keep,
)
from .._descent import (
    _ADAM_STEP_LIMIT,
    _MOMENTS,
    _descent,
    _wanted_moments,
)
from .._layers import DenseGLE, _latest_change
from .._owned import MOMENTS, at_home
from .._library_binding import Cancellation
from .._schedules import foreseeable
from ._dense_network import (
    _CANCELLED,
    _DIVERGED,
    _STORAGE,
    PARTS,
    DenseNetwork,
    DensePopulation,
    FitStopped,
    NetworkError,
)
from ._observed_fit import GIVEN_UP, Observation
from .._live import as_view

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import TypeVar

    from typing_extensions import Buffer, Unpack

    from .._network import MultilayerGLE
    from .._owned_population import OwnedPopulation
    from .._population import GLEPopulation
    from .._types import Checkpoint, FitPlan, FitRule, Timing, Trained
    from ._between_passes import BetweenPasses
    from ._dense_network import Fitted
    from ._observed_fit import FitArrays, Question

    # What a call of the library makes.
    Made = TypeVar("Made")

# The settings of `train` the library has. A fit with any other one is taken in Python.
_SETTINGS: Final = frozenset({"weight_decay", "momentum", "nesterov", "optimizer", "betas", "epsilon", "threads",
                              "eta_backward", "pal_noise", "pal_rate", "pal_decay", "pal_seed", "eta_tau", "vectorized", "timed"})


class LibraryFit(ABC):
    """A copy of the state of one network, or of a population's, in the library's layout, and how to train it.

    `owner` is the network or the population, which counts the steps. The library trains the copy, so each subclass
    lends it the networks from where they live, and gives them back what became of them.
    """

    def __init__(self, owner: Trained, native: DenseNetwork | DensePopulation, rates: list[float],
                 rule: FitRule) -> None:
        self._owner, self._native, self._rates, self._rule = owner, native, rates, rule
        # How the library writes a checkpoint as `save` does.
        self.text = 2 if isinstance(native, DensePopulation) else 1
        # Whether the networks here are up to date, so that those of the library are not to replace them.
        self._current = True

    @abstractmethod
    def kept_structure(self) -> bool:
        """Whether every layer still consists of what the library was told."""

    @abstractmethod
    def lend(self) -> None:
        """Give the library the networks as they are here."""

    @abstractmethod
    def give_back(self) -> None:
        """Take the networks as the library has them."""

    def taken(self, observation: Observation | None, arguments: dict[str, Any]) -> Fitted[Any]:
        """What the library makes of the networks it was lent."""
        return self._native.fit(**arguments, observation=observation)

    def run(self, inputs: Buffer, targets: Buffer, validation: tuple[Buffer, Buffer] | None, *,
            between: BetweenPasses | None = None, **plan: Unpack[FitPlan]) -> Fitted[Any]:
        """Train, and leave the networks as the last pass did, or as the best one where the plan asks for it."""
        observation = None if between is None else between.observation(self)
        self.lend()

        def passes(cancelled: Cancellation | None) -> Fitted[Any]:
            return self.taken(observation, {"inputs": inputs, "targets": targets, "rates": self._rates,
                                            "validation": validation, "cancelled": cancelled, **plan, **self._rule})

        try:
            return _interruptible(passes, observation)
        except FitStopped as stopped:
            if stopped.status == _CANCELLED and between is not None and between.handed_over:
                return stopped.fitted
            if stopped.status != _DIVERGED:
                raise
            losses = stopped.fitted.losses
            article = "a" if isinstance(self._native, DensePopulation) else "the"
            raise FloatingPointError(f"{article} loss became {losses[-1]} at epoch {len(losses) - 1}; lower eta") from None
        except NetworkError as error:
            if error.status == _STORAGE:
                raise OSError(str(error)) from None
            raise
        finally:
            self.give_back()
            self.close()

    def close(self) -> None:
        """Take back what the networks only had for the fit."""

    def checked_rate(self, rate: float) -> float:
        """A pass's learning rate, once `train` would take it."""
        _, _, _, _, fine = _step_parameters(1, self._rule["dt"], self._rule["tau_m"], self._rule["tau_r"], rate)
        _weight_keep(fine, self._rule["weight_decay"])  # type: ignore[typeddict-item]  # settled() names it in every rule
        return rate

    def entries(self, values: array[float], everyone: int) -> Sequence[Any]:
        """The losses of successive passes, each as the network or the population reports one."""
        return self._native._entries(values, everyone)

    def best_states(self, best_epoch: int | None, arrays: FitArrays) -> list[Checkpoint] | None:
        """A checkpoint of each network as it was after the best pass, where the fit kept them."""
        if best_epoch is None or not len(arrays.best_cells):
            return None
        best = type(self._native).lying_in(arrays.best_counts, arrays.best_cells)
        return [network.state_dict() for network in networks_of(best)]


class NativeFit(LibraryFit):
    """The fit of a network on the CPU, in the memory that the library keeps it in."""

    # The layers that have some of their moments only for as long as the fit lasts, each with how many of them are its own.
    lent_moments: Sequence[tuple[DenseGLE, int]] = ()

    def __init__(self, network: MultilayerGLE, moments: int, rates: list[float], rule: FitRule) -> None:
        self._network, self._home = network, at_home(network, moments)
        super().__init__(network, self._home.arrays(), rates, rule)
        self._structure = self.structure()
        # The change after which the layers were last looked at.
        self._seen = _latest_change[0]

    def kept_structure(self) -> bool:
        return self._seen == _latest_change[0] or self._structure == self.structure()

    def structure(self) -> list[tuple[Any, ...]]:
        """What the library's layout depends on in the network."""
        kept = self._native._counts[MOMENTS]
        return [(type(layer), layer.batch, layer.inputs, layer.outputs, layer.activation, *_extras(layer),
                 kept < 2 and len(layer.second_moment) > 0, kept < 1 and len(layer.velocity) > 0)
                for layer in self._network._layers]

    def lend(self) -> None:
        if self._seen != _latest_change[0]:
            # Code of the caller's may have given the network other memory, as a checkpoint that it loads does.
            self._home = self._home.handed_to(at_home(self._network))
            self._home.scaled()
            self._seen = _latest_change[0]
        self._current = False

    def close(self) -> None:
        for layer, own in self.lent_moments:
            layer._drop_moments(_MOMENTS[own:])

    def give_back(self) -> None:
        if self._current:
            return
        self._home.show_scales()
        self._network._block_learner.continues = False
        self._current = True


class PopulationFit(LibraryFit):
    """The fit of a population on the CPU, in the memory that the library keeps it in."""

    def __init__(self, owner: GLEPopulation, rates: list[float], rule: FitRule) -> None:
        self._population = owner
        self._own = self._held()
        super().__init__(owner, self._own.arrays, rates, rule)
        self._structure = self._described()

    def _held(self) -> OwnedPopulation:
        """The memory that the population has now. A checkpoint that a program loads gives it another."""
        held = self._population._owned
        assert held is not None  # a population on the CPU has one
        return held

    def _described(self) -> tuple[Any, ...]:
        held = self._held()
        return held._shape, held.counts[MOMENTS]

    def kept_structure(self) -> bool:
        return self._structure == self._described()

    def lend(self) -> None:
        held = self._held()
        if held is not self._own:
            # The fit goes on in its own memory, from where the checkpoint is.
            self._own.take_over(held.arrays)
        self._current = False

    def give_back(self) -> None:
        if not self._current and self._held() is not self._own:
            self._held().take_over(self._own.arrays)
        self._population._block_learner.continues = False
        self._current = True


def _interruptible(work: Callable[[Cancellation | None], Made], observation: Observation | None) -> Made:
    """Do `work`, and cancel it when a signal such as Ctrl-C or what observes it raises.

    In the main thread the work goes to a thread of its own, since the library would keep signals waiting. The
    observation still watches from the thread that asked for the fit.
    """
    if threading.current_thread() is not threading.main_thread():
        return _guarded(work, observation)
    requests: SimpleQueue[Question | None] = SimpleQueue()
    replies: SimpleQueue[int] = SimpleQueue()
    cancelled, closing = Cancellation(), threading.Event()
    results: list[Made] = []
    errors: list[BaseException] = []
    watch = None if observation is None else observation.watch

    def asked(*question: Unpack[Question]) -> int:
        if closing.is_set():
            return GIVEN_UP
        requests.put(question)
        return replies.get()

    def worker() -> None:
        try:
            results.append(work(cancelled))
        except BaseException as error:  # noqa: BLE001 - raised again in the thread that asked
            errors.append(error)
        finally:
            requests.put(None)

    if observation is not None and watch is not None:
        observation.watch = asked
    thread = threading.Thread(target=worker, name="elisa-learn-fit")
    thread.start()
    try:
        while (question := requests.get()) is not None:
            replies.put(watch(*question))  # type: ignore[misc]  # nothing asks but what is watched
        thread.join()
    except BaseException:
        closing.set()
        cancelled.set()
        replies.put(GIVEN_UP)
        thread.join()
        raise
    if errors:
        raise errors[0]
    return results[0]


def _guarded(work: Callable[[Cancellation | None], Made], observation: Observation | None) -> Made:
    """Do `work` in this thread, and raise what its observation raised once the library has returned."""
    if observation is None or observation.watch is None:
        return work(None)
    watch = observation.watch
    errors: list[BaseException] = []

    def careful(*question: Unpack[Question]) -> int:
        try:
            return watch(*question)
        except BaseException as error:  # noqa: BLE001 - raised again in the thread that asked
            errors.append(error)
            return GIVEN_UP

    observation.watch = careful
    try:
        return work(None)
    finally:
        if errors:
            raise errors[0]


def _extras(layer: DenseGLE) -> list[str]:
    """What the layer has besides its weights, by the library's names."""
    extras = [name for name in ("tau_m", "tau_r", "backward_weights") if getattr(layer, name) is not None]
    return extras + ["plasticity"] * (len(layer.plasticity) > 0) + ["learns_time_constants"] * layer.learns_time_constants


def settled(owner: Trained, layers: Sequence[DenseGLE], epochs: int, schedule: Callable[[int], float] | None, seed: int,
            steps: int, timing: Timing, settings: Mapping[str, Any],
            threads: int = 1) -> tuple[list[float], FitRule, tuple[str, ...]] | None:
    """The learning rates of a fit's passes of `steps` steps, the rule of its steps, and the moments that descent needs.

    `owner` counts the steps behind the networks whose `layers` learn. None says that the library cannot take the fit:
    `train` says what is wrong with a setting that it refuses.
    """
    if not epochs or not settings.keys() <= _SETTINGS or (settings.get("timed") and owner._gpu is None):
        return None
    if owner._adam_steps + epochs * steps > _ADAM_STEP_LIMIT:
        return None
    try:
        return _ruled(owner, layers, epochs, schedule, timing, settings, threads)
    except (TypeError, ValueError, OverflowError):
        return None


def _ruled(owner: Trained, layers: Sequence[DenseGLE], epochs: int, schedule: Callable[[int], float] | None,
           timing: Timing, settings: Mapping[str, Any], threads: int) -> tuple[list[float], FitRule, tuple[str, ...]]:
    """What `settled` answers, once every setting is known to be sound."""
    dt, tau_m, tau_r, eta = timing
    if schedule is None:
        rates = [eta] * epochs
    else:
        # The rates of any other schedule are asked for before each pass.
        rates = [schedule(epoch) for epoch in range(epochs)] if foreseeable(schedule) else [0.0] * epochs
    for rate in set(rates):
        _, step, _, _, fine = _step_parameters(1, dt, tau_m, tau_r, rate)
        _weight_keep(fine, settings.get("weight_decay", 0.0))
    for layer in layers:
        _check_time_constants(layer, step)
    momentum, nesterov, adam = _descent(
        settings.get("optimizer", "sgd"), settings.get("momentum", 0.0), settings.get("nesterov", False),
        settings.get("betas"), settings.get("epsilon"), owner._adam_steps)
    rule: FitRule = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r, "weight_decay": settings.get("weight_decay", 0.0),
                     "momentum": momentum, "nesterov": nesterov, "threads": threads,
                     "vectorized": bool(settings.get("vectorized", False))}
    alignment = _alignment(settings.get("pal_noise", 0.0), settings.get("pal_rate", 0.0), settings.get("pal_decay"),
                           settings.get("pal_seed", 0), owner._steps)
    rule["eta_backward"] = _finite_fp32(settings.get("eta_backward", 0.0), "eta_backward")
    rule["eta_tau"] = _eta_scale(settings.get("eta_tau", 0.0), "eta_tau")
    rule["pal_noise"], rule["pal_rate"] = alignment["deviation"], alignment["rate"]
    rule["pal_decay"], rule["pal_seed"] = alignment["decay"], alignment["seed"]
    rule["adam"] = adam["stepping"]
    if adam["stepping"]:
        rule["second_decay"], rule["epsilon"] = adam["second_decay"], adam["epsilon"]
    return rates, rule, _wanted_moments(momentum, adam)


def unkept(owner: Trained, layers: Sequence[DenseGLE], epochs: int, schedule: Callable[[int], float] | None, steps: int,
           timing: Timing, settings: Mapping[str, Any]) -> ValueError:
    """Why a fit cannot be kept for `resume`, which only the library does. An unsound setting raises its own error."""
    from .._workflow import _FITTED_BY
    alone = {"eta_tau", "vectorized"} if type(owner).__name__ == "GLEPopulation" else set()
    unknown, own = sorted(settings.keys() - (_SETTINGS - alone)), sorted(_FITTED_BY.intersection(vars(owner)))
    if not epochs:
        reason = "there are no passes"
    elif type(owner).__name__ not in ("MultilayerGLE", "GLEPopulation"):
        reason = f"{type(owner).__name__} trains in its own way"
    elif own:
        reason = f"{own[0]} is not the library's own"
    elif unknown:
        reason = f"it has no setting {unknown[0]} for {type(owner).__name__}"
    elif settings.get("timed") and owner._gpu is None:
        reason = "only a GPU's phases can be timed"
    elif owner._adam_steps + epochs * steps > _ADAM_STEP_LIMIT:
        reason = f"it would take more than {_ADAM_STEP_LIMIT} Adam steps"
    else:
        _ruled(owner, layers, epochs, schedule, timing, settings, 1)
        reason = ("its layers are not as the library needs them" if owner._gpu is None else "the backend was built without passes")
    return ValueError(f"resume needs a fit that the library takes, and it does not take this one: {reason}")


def native_fit(network: MultilayerGLE, epochs: int, schedule: Callable[[int], float] | None, seed: int, steps: int,
               threads: int, timing: Timing, settings: Mapping[str, Any], *, kept: bool = False) -> NativeFit | None:
    """How the library would take these passes of a network on the CPU, or None where Python has to, as `settled` says.

    A fit that is `kept` lends all layers the moments that one of them has.
    """
    layers = network._layers
    if network._gpu is not None:
        return None
    try:
        network._validated_state()
        found = settled(network, layers, epochs, schedule, seed, steps, timing, settings, threads)
        if found is None:
            return None
        rates, rule, moments = found
        own = [2 if len(layer.second_moment) else 1 if len(layer.velocity) else 0 for layer in layers]
        lends = not moments and any(own) and not all(own)
        if lends and not kept:
            # Plain descent writes its steps to the velocities a layer has from before.
            return None
        fit = NativeFit(network, max(len(moments), *own), rates, rule)
        if lends:
            fit.lent_moments = tuple(zip(layers, own))
        return fit
    except (TypeError, ValueError, OverflowError):
        return None


def population_fit(owner: GLEPopulation, epochs: int, schedule: Callable[[int], float] | None, seed: int, steps: int,
                   threads: int, timing: Timing, settings: Mapping[str, Any]) -> PopulationFit | None:
    """How the library would take these passes of a population on the CPU, or None where Python has to, as `settled` says."""
    # Only `MultilayerGLE.train` can take its sums in another order.
    found = None if "vectorized" in settings else settled(owner, owner._layers, epochs, schedule, seed, steps, timing,
                                                          settings, threads)
    if found is None:
        return None
    rates, rule, moments = found
    owner._start_moments(moments)
    return PopulationFit(owner, rates, rule)


def dense_network_of(model: MultilayerGLE, *, moments: bool = True) -> DenseNetwork:
    """A copy of a CPU network in the library's layout, with all it has learned, and with its moments unless told not to."""
    layers, kept = model._layers, 0
    if moments:
        kept = 2 if any(len(layer.second_moment) for layer in layers) else int(any(len(layer.velocity) for layer in layers))
    native = DenseNetwork._described(1, layers[0].batch, [layers[0].inputs, *(layer.outputs for layer in layers)],
                                     [layer.activation for layer in layers], [_extras(layer) for layer in layers], kept)
    for position, layer in enumerate(layers):
        native.part(position, "eta_scale")[0] = layer.eta_scale
        for name in PARTS:
            values = None if name == "eta_scale" or (not moments and name in _MOMENTS) else getattr(layer, name)
            if values is not None and len(values):
                native.part(position, name)[:] = as_view(values)
    native._counts[2], native._counts[3] = model._steps, model._adam_steps
    return native


def network_to_read(model: MultilayerGLE) -> DenseNetwork:
    """A CPU network for a call that leaves it as it is: its own memory, or a copy where its layers lie elsewhere."""
    owned = model._owned
    return owned.arrays() if owned is not None and owned.holds(model._layers) else dense_network_of(model, moments=False)


def networks_of(native: DenseNetwork | DensePopulation) -> list[MultilayerGLE]:
    """The networks that the library's arrays hold, on the CPU."""
    from .._network import MultilayerGLE
    networks, widths = [], native.widths
    for place in range(native._networks):
        layers = []
        for position, activation in enumerate(native.activations):
            parts = {name: native._part(place, position, name) for name in PARTS}
            given = {name: parts[name] if len(parts[name]) else None for name in ("tau_m", "tau_r", "backward_weights")}
            layer = DenseGLE(native.batch, widths[position], widths[position + 1], parts["weights"], activation=activation,
                             eta_scale=parts["eta_scale"][0], learns_time_constants=len(parts["time_state"]) > 0, **given)
            if len(parts["plasticity"]):
                layer.plasticity = array("f", parts["plasticity"])
            layer.velocity, layer.second_moment = array("f", parts["velocity"]), array("f", parts["second_moment"])
            for name, values in parts.items():
                if name != "eta_scale" and len(values):
                    as_view(getattr(layer, name))[:] = values
            layers.append(layer)
        network = MultilayerGLE(layers)
        network._steps, network._adam_steps = native._taken_by(place)
        networks.append(network)
    return networks

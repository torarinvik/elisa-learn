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
    _VELOCITY,
    _descent,
    _wanted_moments,
)
from .._layers import DenseGLE, _latest_change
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

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from typing import TypeVar

    from typing_extensions import Buffer, Unpack

    from .._network import MultilayerGLE
    from .._types import Checkpoint, FitPlan, FitRule, Timing, Trained
    from ._between_passes import BetweenPasses
    from ._dense_network import Fitted
    from ._observed_fit import FitArrays, Question

    # What a call of the library makes.
    Made = TypeVar("Made")

# The settings of `train` the library has. A fit with any other one is taken in Python.
_SETTINGS: Final = frozenset({"weight_decay", "momentum", "nesterov", "optimizer", "betas", "epsilon", "threads",
                              "eta_backward", "pal_noise", "pal_rate", "pal_decay", "pal_seed", "eta_tau", "vectorized"})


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

    def checked_rate(self, rate: float) -> float:
        """A pass's learning rate, once `train` would take it."""
        _, _, _, _, fine = _step_parameters(1, self._rule["dt"], self._rule["tau_m"], self._rule["tau_r"], rate)
        _weight_keep(fine, self._rule["weight_decay"])  # type: ignore[typeddict-item]  # settled() names it in every rule
        return rate

    def best_states(self, best_epoch: int | None, arrays: FitArrays) -> list[Checkpoint] | None:
        """A checkpoint of each network as it was after the best pass, where the fit kept them."""
        if best_epoch is None or not len(arrays.best_cells):
            return None
        best = type(self._native).__new__(type(self._native))
        best._places = {}
        best._keep_in(arrays.best_counts, arrays.best_cells)
        return [network.state_dict() for network in networks_of(best)]


class NativeFit(LibraryFit):
    """The fit of networks on the CPU, which `members` gives."""

    def __init__(self, owner: Trained, members: Callable[[], Sequence[MultilayerGLE]],
                 native: DenseNetwork | DensePopulation, moments: tuple[str, ...], rates: list[float],
                 rule: FitRule) -> None:
        super().__init__(owner, native, rates, rule)
        self._members, self._moments, self._begun = members, moments, owner._steps
        # The parts each layer has, or will have once it has taken a step. The scale is a number of its own.
        self._kept = [[name for name in PARTS if name in moments or (name not in ("eta_scale", *_MOMENTS)
                                                                     and len(getattr(layer, name) or ()))]
                      for layer in members()[0]._layers]
        self._structure = self.structure()
        # The change after which the buffers were last looked up, and what was found.
        self._seen: int | None = None
        self._paired: list[tuple[memoryview[float], Any]] = []

    def kept_structure(self) -> bool:
        return self._seen == _latest_change[0] or self._structure == self.structure()

    def structure(self) -> list[tuple[Any, ...]]:
        """What the library's layout depends on in every layer."""
        return [(type(layer), layer.batch, layer.inputs, layer.outputs, layer.activation, *_extras(layer),
                 *(name for name in ("velocity", "second_moment") if len(getattr(layer, name)) and name not in self._moments))
                for _, _, layer in self._layers()]

    def _layers(self) -> Iterator[tuple[int, int, DenseGLE]]:
        for network, member in enumerate(self._members()):
            for position, layer in enumerate(member._layers):
                yield network, position, layer

    def _parts(self) -> list[tuple[memoryview[float], Any]]:
        """Each buffer the networks keep, after its place among the library's cells."""
        # Every new layer, and every new buffer of one, counts as a change.
        if self._seen != _latest_change[0]:
            self._paired = [(self._native._part(network, position, name), getattr(layer, name))
                            for network, position, layer in self._layers() for name in self._kept[position]]
            self._seen = _latest_change[0]
        return self._paired

    def lend(self) -> None:
        for place, values in self._parts():
            # A layer has no moments before its first step with them.
            place[:] = memoryview(values) if len(values) else memoryview(bytes(4 * len(place))).cast("f")
        for network, position, layer in self._layers():
            self._native._part(network, position, "eta_scale")[0] = layer.eta_scale
        self._native._counts[2:4] = array("Q", (self._owner._steps, self._owner._adam_steps))
        self._current = False

    def give_back(self) -> None:
        if self._current:
            return
        # A fit stopped before its first step leaves a layer without moments as it was.
        missing = () if self._native.steps == self._begun else self._moments
        for member in self._members():
            member._start_moments(missing)
        for network, position, layer in self._layers():
            scale = self._native._part(network, position, "eta_scale")[0]
            if layer.eta_scale != scale:
                layer.eta_scale = scale
        for place, values in self._parts():
            if len(values):
                memoryview(values)[:] = place
        for one in (*self._members(), self._owner):
            one._steps, one._adam_steps = self._native._counts[2:4]
            one._block_learner.continues = False
        self._current = True


class OwnedFit(NativeFit):
    """The fit of one CPU network in the memory that the library keeps it in, so that nothing is copied."""

    def lend(self) -> None:
        network, = self._members()
        if self._seen is None:
            network._start_moments(self._moments)
            self._home = network._owned
        elif self._seen == _latest_change[0] and network._owned is self._home:
            self._current = False
            return
        home = self._home
        assert home is not None  # native_fit() has looked
        if network._owned is not home or not home.holds():
            # Code of the caller's gave the network other memory, as a checkpoint that it loads does.
            home.take_back(network)
            network._owned = home
        self._native = native = home.arrays()
        self._scales = [(layer, native._part(0, position, "eta_scale")) for position, layer in enumerate(network._layers)]
        self._seen, self._current = _latest_change[0], False

    def give_back(self) -> None:
        if self._current:
            return
        for layer, scale in self._scales:
            if layer.eta_scale != scale[0]:
                layer.eta_scale = scale[0]
        network, = self._members()
        network._block_learner.continues = False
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
    if not epochs or not settings.keys() <= _SETTINGS:
        return None
    if owner._adam_steps + epochs * steps > _ADAM_STEP_LIMIT:
        return None
    dt, tau_m, tau_r, eta = timing
    try:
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
    except (TypeError, ValueError, OverflowError):
        return None


def native_fit(owner: Trained, current: Callable[[], Sequence[MultilayerGLE]], epochs: int,
               schedule: Callable[[int], float] | None, seed: int, steps: int, threads: int,
               timing: Timing, settings: Mapping[str, Any], *,
               population: bool = False) -> NativeFit | None:
    """How the library would take these passes of networks on the CPU, or None where Python has to, as `settled` says."""
    members = current()
    first = members[0]._layers
    layers = [layer for member in members for layer in member._layers]
    if population and "vectorized" in settings:
        # Only `MultilayerGLE.train` has the setting.
        return None
    if any(member._gpu is not None for member in members) or any(type(layer) is not DenseGLE for layer in layers):
        return None
    activations, extras = [layer.activation for layer in first], [_extras(layer) for layer in first]
    if any((layer.activation, _extras(layer)) != (activations[position], extras[position])
           for member in members[1:] for position, layer in enumerate(member._layers)):
        return None
    try:
        for member in members:
            member._validated_state()
        found = settled(owner, layers, epochs, schedule, seed, steps, timing, settings, threads)
        if found is None:
            return None
        rates, rule, moments = found
        velocities = [len(layer.velocity) > 0 for layer in layers]
        if not moments and any(velocities):
            # Plain descent writes its steps to the velocities a layer has from before.
            if not all(velocities):
                return None
            moments = _VELOCITY
        kind = DensePopulation if population else DenseNetwork
        native = kind._described(len(members), first[0].batch, [first[0].inputs, *(layer.outputs for layer in first)],
                                 activations, extras, len(moments))
    except (TypeError, ValueError, OverflowError):
        return None
    owned = None if population else members[0]._owned
    kind_of_fit = NativeFit if owned is None or not owned.holds() else OwnedFit
    return kind_of_fit(owner, current, native, moments, rates, rule)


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
                native.part(position, name)[:] = memoryview(values)
    native._counts[2], native._counts[3] = model._steps, model._adam_steps
    return native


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
                    memoryview(getattr(layer, name))[:] = values
            layers.append(layer)
        network = MultilayerGLE(layers)
        network._steps, network._adam_steps = native._counts[2:4]
        networks.append(network)
    return networks

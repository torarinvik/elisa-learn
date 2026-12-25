"""Networks of one shape trained side by side."""

from __future__ import annotations

from array import array
from functools import partial
import json
from operator import attrgetter, index, ne
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, SupportsIndex

from ._callers import Uncopied, take_from
from ._layers import _MODEL_PARTS, _borrowed, _layer_checkpoint, _model_part, _templates
from ._network import MultilayerGLE, _adam_count
from ._arguments import (_alignment, _check_time_constants, _eta_scale, _finite_fp32, _step_parameters,
                         _population_thread_count, _weight_keep)
from ._gpu_training._blocks import BlockLearner, train_population_blocks
from ._device_chunk import DeviceChunk
from ._descent import _MOMENTS, _descent, _wanted_moments
from ._devices import _check_device
from ._population_fit import PopulationFitting
from ._population_frames import PackedFrames
from ._gpu_training._sequences import train_sequences
from ._history import _fit_history
from ._schedules import foreseeable
from .networks import _native_fit
from ._workflow import _FITTED_BY, _RUN_BY, _chunk, _fitting_threads, _repeat
from ._network_rule import network_rule
from ._owned_population import OwnedPopulation
from .networks._dense_network import WIDE_SEED

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from typing_extensions import Self, Unpack

    from ._gpu_training._gpu import GPUTraining
    from ._history import FitHistory
    from ._layers import DenseGLE
    from ._types import (Activation, AlignmentChoice, AlignmentRule, BeforeStep, BlockOptimizer, Boundary,
                         Checkpoint, DescentChoice, DescentRule, Device, Dynamics, FilePath, Floats, Integration, LibraryRule,
                         MatrixPrecision, NetworkOptions, ObservedPlan, Optimizer, PopulationFit, PopulationFrames, PopulationMetrics,
                         PopulationSequences, PopulationStep, Schedule, TapePrecision, Timing)
    from .networks._dense_network import DensePopulation, Fitted


def _kind(layer: DenseGLE) -> tuple[object, ...]:
    """What a layer's device layout depends on beyond its shape. A layer without moments gets them at zero beside one that has some."""
    return (layer.activation, layer.eta_scale,
            *(_model_part(layer, name) is None for name in _MODEL_PARTS if name not in _MOMENTS))


def _refuse_kinds(members: Sequence[MultilayerGLE]) -> None:
    """Refuse networks for one GPU whose layers differ in kind, and say which of them does."""
    first = members[0].layers
    for network, member in enumerate(members):
        for place, (layer, other) in enumerate(zip(member.layers, first)):
            if any(map(ne, _kind(layer), _kind(other))):
                raise ValueError("networks on a GPU must use the same kind of layers: activation, learning-rate scale, own time "
                                 f"constants and backward weights, and layer {place} of network {network} is not as that of "
                                 "network 0; train networks of different kinds one by one")


class GLEPopulation(Uncopied, PackedFrames, PopulationFitting):
    """Independent networks of one shape, each trained on its own data.

    The population takes the networks over: the library then keeps them all
    in one place, and using one of them by itself says so. `network(n)`
    takes a copy of one out again. Give the population `network.copy()` to
    keep a network too.

    On a GPU every network trains in the same kernel launches, so many
    small networks cost little more than one. On the CPU the networks are
    shared out among threads. Each goes by its own count of steps, which
    picks the noise of Phaseless Alignment Learning and corrects Adam's
    averages, so networks that have trained apart go on as they would alone.
    """

    _own_copy = "its copy()"

    def __init__(self, networks: Iterable[MultilayerGLE], *, device: Device = "cpu") -> None:
        members = tuple(networks)
        if not members:
            raise ValueError("networks must contain at least one MultilayerGLE")
        _check_device(device)
        if any(member.device != "cpu" for member in members):
            raise ValueError("networks must be CPU networks; the population moves them to its device")
        layers = [layer for member in members for layer in member.layers]
        if len(set(map(id, layers))) != len(layers):
            raise ValueError("the networks of a population must not share layers: give it copies")
        self._device, self._count = device, len(members)
        self._block_learner = BlockLearner(self)
        self._take(members)

    def _take(self, members: Sequence[MultilayerGLE]) -> None:
        """Take these networks over, once they are known to go together."""
        shapes = [[(layer.batch, layer.inputs, layer.outputs) for layer in member.layers] for member in members]
        # The memory of the networks, which on a GPU belongs to their trainer.
        self._owned: OwnedPopulation | None = None
        self._gpu: GPUTraining | None = None
        if self._device == "cpu":
            self._owned = OwnedPopulation(members)
        else:
            from ._gpu_training._gpu import GPUTraining
            if any(shape != shapes[0] for shape in shapes):
                raise ValueError("networks must share one shape: batch size and every layer's width")
            _refuse_kinds(members)
            for member in members:
                member._validated_state()
            self._gpu = GPUTraining(self._device, [member.layers for member in members],
                                    list(map(attrgetter("_steps", "_adam_steps"), members)))
        self._shape = shapes[0]
        # The shapes of every network's layers, and what of them never changes.
        self._layers = _templates(layer for member in members for layer in member.layers)
        for place, member in enumerate(members):
            where = (f"network {place} of {self!r} now, which took it over: `network({place})` of the population is a copy of it. "
                     "Give a population `network.copy()` to keep a network too")
            for layer in member.layers:
                take_from(layer, f"the layer belongs to {where}")
            take_from(member, f"this is {where}")

    @property
    def _home(self) -> OwnedPopulation | GPUTraining:
        """What holds the networks."""
        home = self._owned if self._gpu is None else self._gpu
        assert home is not None  # one of them does
        return home

    @property
    def _steps(self) -> int:
        """How many steps the first network has taken."""
        return self._home.taken_by(0)[0]

    @property
    def _adam_steps(self) -> int:
        """How many of them stepped by Adam."""
        return self._home.taken_by(0)[1]

    def __getstate__(self) -> dict[str, Any]:
        """What a deep or pickled copy keeps: the networks one by one."""
        state = {name: value for name, value in vars(self).items() if name not in ("_owned", "_gpu", "_layers", "_block_learner")}
        return {**state, "_members": tuple(map(self.network, range(self._count)))}

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Those written before the library held populations have more in them, which is made anew.
        self.__dict__.update((name, value) for name, value in state.items() if name not in ("_members", "_gpu", "_layers"))
        self._block_learner = BlockLearner(self)
        self._take(state["_members"])

    @classmethod
    def from_widths(cls, count: SupportsIndex, batch: SupportsIndex, widths: Iterable[SupportsIndex], *, seed: int = 0,
                    device: Device = "cpu", **options: Unpack[NetworkOptions]) -> Self:
        """`count` networks built by MultilayerGLE.from_widths, each from its own seeds.

        Network `n` draws its layers from seed + n * layers onward, so no
        two layers share a seed. Every other keyword reaches from_widths.
        """
        count, widths = index(count), list(widths)
        if count < 1:
            raise ValueError("count must be at least 1")
        layers = len(widths) - 1
        return cls((MultilayerGLE.from_widths(batch, widths, seed=seed + network * layers, **options)
                    for network in range(count)), device=device)

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        widths = (self._shape[0][1], *(outputs for _, _, outputs in self._shape))
        return (f"GLEPopulation(networks={self._count}, batch={self._shape[0][0]}, widths={widths}, "
                f"device={self._device!r})")

    @property
    def device(self) -> Device:
        return self._device

    @property
    def device_metrics(self) -> PopulationMetrics | None:
        """GPU execution time for the last chunk, and the device memory the networks' buffers hold now."""
        if self._gpu is None:
            return None
        return self._gpu.metrics()

    def reset_state(self) -> None:
        """Start a new trajectory on every network, keeping the weights and biases."""
        if self._gpu is not None:
            self._gpu.reset()
        else:
            self._home.arrays.rest()  # type: ignore[union-attr]  # the CPU's
        self._block_learner.continues = False

    def train(self, inputs: PopulationFrames | DeviceChunk, targets: PopulationFrames | DeviceChunk, *, dt: float,
              tau_m: float, tau_r: float, eta: float, eta_backward: float = 0.0, weight_decay: float = 0.0,
              momentum: float = 0.0, nesterov: bool = False, optimizer: Optimizer = "sgd",
              betas: tuple[float, float] | None = None, epsilon: float | None = None, pal_noise: float = 0.0,
              pal_rate: float = 0.0, pal_decay: float | None = None, pal_seed: SupportsIndex = 0,
              threads: SupportsIndex | None = None, timed: bool = False) -> tuple[float, ...]:
        """Train every network on its own chunk and return each pre-update mean squared error.

        Inputs hold one sequence per network: FP32 with shape
        (networks, steps, batch, width), or a sequence of the per-network
        sequences MultilayerGLE.train accepts. Targets match, with the output
        width. Every network takes the same number of steps. On the CPU,
        threads caps how many threads share the networks; the result does
        not depend on it. By default it takes up to 16, or, with more
        networks than that and a chunk that fits in half the shared cache,
        every available CPU up to 32 and one per network. eta_backward is the learning rate of the layers'
        backward weights, and weight_decay, momentum, nesterov, optimizer,
        betas, epsilon, the pal_ settings and timed work as MultilayerGLE.run() describes;
        each network keeps its own moments. Inputs and targets may instead
        both be the DeviceChunks to_device() gives.
        """
        if isinstance(inputs, DeviceChunk) != isinstance(targets, DeviceChunk):
            raise TypeError("inputs and targets must both come from to_device(), or neither")
        if self._owned is not None:
            if timed:
                raise ValueError("timed needs networks on a GPU, whose phases it times")
            settings = (dt, tau_m, tau_r, eta, eta_backward, weight_decay, optimizer, momentum, nesterov, epsilon, pal_noise,
                        pal_rate, pal_decay, pal_seed, 0.0)
            return self._train_on_cpu(self._owned, inputs, targets, betas, settings, threads)
        integration, noise, (momentum, nesterov, adam) = self._settled(
            dt, tau_m, tau_r, eta, eta_backward, weight_decay, (optimizer, momentum, nesterov, betas, epsilon),
            (pal_noise, pal_rate, pal_decay, pal_seed))
        self._start_moments(_wanted_moments(momentum, adam))
        frames, wanted, _ = self._even(inputs, targets)
        losses = self._gpu.run(  # type: ignore[union-attr]  # it has one
            frames, wanted, array("f"), len(self._shape), True, integration, weight_decay, noise, (momentum, nesterov, adam),
            timed=timed)
        return losses if self._count > 1 else (losses,)  # type: ignore[return-value]  # one number for a single network

    def _settled(self, dt: float, tau_m: float, tau_r: float, eta: float, eta_backward: float, weight_decay: float,
                 descent: DescentChoice, alignment: AlignmentChoice) -> tuple[Integration, AlignmentRule, DescentRule]:
        """What a call's settings come to, once they are known to be sound: the numbers that every step takes, and the
        settings of alignment and of descent."""
        backward_rate = _finite_fp32(eta_backward, "eta_backward")
        noise = _alignment(*alignment, self._steps)
        _, dt, tau_m, tau_r, eta = _step_parameters(1, dt, tau_m, tau_r, eta)
        integration = dt, tau_m, tau_r, eta, backward_rate, _weight_keep(eta, weight_decay)
        rule = _descent(*descent, self._adam_steps)
        for layer in self._layers:
            _check_time_constants(layer, dt)
        return integration, noise, rule

    def _runs_itself(self) -> bool:
        """Whether no method of the caller's runs the population where it does not learn."""
        return type(self) is GLEPopulation and _RUN_BY.isdisjoint(vars(self))

    def _fits_natively(self) -> bool:
        """Whether the library may take a fit's passes. A population with one of a fit's methods of its own is trained
        by those."""
        return type(self) is GLEPopulation and _FITTED_BY.isdisjoint(vars(self))

    def train_blocks(self, inputs: PopulationFrames, targets: PopulationFrames, *, block: int, dt: float, tau_m: float,
                     tau_r: float, eta: float, boundary: Boundary = "calibrated", forgetting: float = 0.99,
                     whiten: float = 0.0, whiten_cut: float | None = None, whiten_band: float = 0.0,
                     weight_decay: float = 0.0, optimizer: BlockOptimizer = "sgd", momentum: float = 0.0,
                     nesterov: bool = False, betas: tuple[float, float] | None = None, epsilon: float | None = None,
                     damping: float = 0.1, curvature_decay: float = 0.95, trust: bool = False,
                     probe_seed: SupportsIndex = 0, probe_every: int = 4, damping_floor: float = 0.01,
                     step_bound: float | None = 0.005, matrix_precision: MatrixPrecision = "single",
                     tape_precision: TapePrecision = "single", curvature_block: int = 0, invert_every: int = 1,
                     first_sample: int = 0, whole_batch: int | None = None,
                     before_step: BeforeStep | None = None) -> tuple[float, ...]:
        """Train every network on its own chunk with exact credit over blocks of `block` steps, on a GPU.

        Every network runs in the same kernel launches and learns as
        MultilayerGLE.train_blocks describes, with its own gains, moments,
        curvature and block buffer. Inputs and targets hold one sequence
        per network, as `train` takes them, and every network takes the
        same number of steps. With Gauss-Newton steps the trust region
        keeps or refuses each network's step by its own block loss.
        before_step, first_sample and whole_batch work as they do for one
        network; a BlockPause holds every network's block.
        Returns each network's mean squared error before its blocks' steps.
        """
        return train_population_blocks(self, inputs, targets, block=block, dt=dt, tau_m=tau_m, tau_r=tau_r, eta=eta,
                                       boundary=boundary, forgetting=forgetting, whiten=whiten, whiten_cut=whiten_cut,
                                       whiten_band=whiten_band, weight_decay=weight_decay, optimizer=optimizer,
                                       momentum=momentum, nesterov=nesterov, betas=betas, epsilon=epsilon,
                                       damping=damping, curvature_decay=curvature_decay, trust=trust,
                                       probe_seed=probe_seed, probe_every=probe_every, damping_floor=damping_floor,
                                       step_bound=step_bound, matrix_precision=matrix_precision,
                                       tape_precision=tape_precision, curvature_block=curvature_block,
                                       invert_every=invert_every, first_sample=first_sample, whole_batch=whole_batch,
                                       before_step=before_step)

    def train_sequences(self, inputs: PopulationSequences, targets: PopulationSequences, *, dt: float, tau_m: float,
                        tau_r: float, eta: float | Iterable[float], whiten: float = 0.0,
                        whiten_cut: float | None = None, whiten_band: float = 0.0, weight_decay: float = 0.0,
                        optimizer: BlockOptimizer = "sgd", momentum: float = 0.0, nesterov: bool = False,
                        betas: tuple[float, float] | None = None, epsilon: float | None = None, damping: float = 0.1,
                        curvature_decay: float = 0.95, probe_seed: SupportsIndex = 0, probe_every: int = 4,
                        damping_floor: float = 0.01, step_bound: float | None = 0.005,
                        matrix_precision: MatrixPrecision = "single", tape_precision: TapePrecision = "single",
                        curvature_block: int = 0, invert_every: int = 1) -> tuple[tuple[float, ...], ...]:
        """Train every network on its own independent sequences in one call, on a GPU.

        Each network learns as MultilayerGLE.train_sequences describes, and
        every network runs in the same kernel launches. inputs and targets
        hold each network's sequences, with shapes (networks, sequences,
        steps, batch, inputs) and (networks, sequences, steps, batch,
        outputs), or one network's sequences for each network; every
        network takes as many sequences of as many steps. Returns, for each
        sequence, each network's mean squared error.
        """
        losses = train_sequences(self, inputs, targets, dt=dt, tau_m=tau_m, tau_r=tau_r, eta=eta, whiten=whiten,
                                 whiten_cut=whiten_cut, whiten_band=whiten_band, weight_decay=weight_decay,
                                 optimizer=optimizer, momentum=momentum, nesterov=nesterov, betas=betas,
                                 epsilon=epsilon, damping=damping, curvature_decay=curvature_decay,
                                 probe_seed=probe_seed, probe_every=probe_every, damping_floor=damping_floor,
                                 step_bound=step_bound, matrix_precision=matrix_precision,
                                 tape_precision=tape_precision, curvature_block=curvature_block,
                                 invert_every=invert_every)
        return tuple(each if isinstance(each, tuple) else (each,) for each in losses)

    def _start_moments(self, names: tuple[str, ...]) -> None:
        """Give every network's layers zero moments `names` where they keep none yet."""
        self._home.remember(len(names))

    def _refused(self, dt: float) -> NoReturn:
        """Say what is wrong with networks that the library refused."""
        for layer in self._layers:
            _check_time_constants(layer, dt)
        raise ValueError("every layer needs finite tau_m and tau_r of at least dt, and a finite eta_scale and plasticity "
                         "that are not negative")

    def _threads(self, threads: SupportsIndex | None, numbers: int) -> int:
        """How many threads share the networks, for so many numbers of frames and targets."""
        return _population_thread_count(threads, 4 * numbers, self._count)

    def _train_on_cpu(self, home: OwnedPopulation, inputs: PopulationFrames | DeviceChunk, targets: PopulationFrames | DeviceChunk,
                      betas: tuple[float, float] | None, settings: tuple[Any, ...], threads: SupportsIndex | None,
                      ) -> tuple[float, ...]:
        frames, wanted, _ = self._even(inputs, targets)
        rule = network_rule(betas, *settings, self._threads(threads, len(frames) + len(wanted)))
        home.remember(2 if rule.adam else 1 if rule.momentum else 0)
        losses = home.train(rule, frames, wanted)  # type: ignore[arg-type]  # no chunk of a CPU's is elsewhere
        if losses is None:
            self._refused(rule.dt)
        return tuple(losses)

    @staticmethod
    def _lessons(inputs: memoryview[float], targets: memoryview[float]) -> tuple[PopulationFrames, PopulationFrames]:
        """A chunk in one buffer, as the library takes it."""
        return inputs, targets

    _library_observes = True

    def _native_fit(self, *fit: Unpack[PopulationFit], **plan: Unpack[ObservedPlan]) -> FitHistory[tuple[float, ...]] | None:
        """The history of every pass, taken in one call to the library, or None where Python has to take them."""
        take = self._prepared_fit(*fit, alone=True, **plan)
        return None if take is None else _fit_history(take())

    def _prepared_fit(self, lessons: tuple[PopulationFrames, PopulationFrames],
                      sequences: tuple[Sequence[Floats], Sequence[Floats]], steps: int, epochs: int,
                      schedule: Schedule | None, timing: Timing,
                      validation: tuple[PopulationFrames, PopulationFrames] | None, settings: PopulationStep, *,
                      alone: bool = False,
                      **plan: Unpack[ObservedPlan]) -> Callable[..., Fitted[tuple[float, ...]]] | None:
        """A function that has the library take every pass, or None where Python has to take them.

        `take(companions=...)` takes them together with networks elsewhere, unless this population is `alone`.
        """
        if not self._fits_natively() or "eta_tau" in settings or not (alone or abs(plan["seed"]) < WIDE_SEED):
            return None
        if "between" not in plan and (self._gpu is not None or not (schedule is None or foreseeable(schedule))):
            return None
        if validation is not None:
            from .networks._between_passes import held_out
            validation, read_again = held_out(partial(self._held_out, validation))
            if "between" in plan:
                plan["between"].read_again = read_again
        if self._gpu is not None:
            from ._gpu_training._fits import device_fit
            native = device_fit(self, epochs, schedule, plan["seed"], steps, timing, settings, population=True)
        else:
            frames = self._count * plan["chunk_steps"] * self._shape[0][0]
            threads = _fitting_threads(settings, lambda given: self._threads(
                given, frames * (self._shape[0][1] + self._shape[-1][2])))
            native = threads and _native_fit.population_fit(self, epochs, schedule, plan["seed"], steps, threads, timing, settings)
        if not native:
            return None
        return partial(native.run, *self._joined(lessons, sequences), validation, **plan)

    def _unkept(self, epochs: int, schedule: Schedule | None, steps: int, timing: Timing, settings: PopulationStep) -> ValueError:
        return _native_fit.unkept(self, self._layers, epochs, schedule, steps, timing, settings)

    def set_eta_scale(self, layer: SupportsIndex, scale: float) -> None:
        """Multiply layer `layer`'s learning rate and weight decay by `scale` in every network from now on.

        0 freezes the layer, as MultilayerGLE.set_eta_scale describes.
        """
        depth = len(self._shape)
        position = range(depth)[index(layer)]
        scale = _eta_scale(scale)
        for each in self._layers[position::depth]:
            each.eta_scale = scale
        self._home.set_eta_scale(position, scale)

    def copy(self, *, device: Device | None = None) -> Self:
        """An independent population with the same parameters and state, on `device` or this one's."""
        target = self._device if device is None else device
        if self._owned is None or target != "cpu" or type(self) is not GLEPopulation:
            return type(self).from_state_dicts(self._checkpoints(_borrowed), device=target)
        other = type(self).__new__(type(self))
        other._device, other._count, other._shape, other._gpu = "cpu", self._count, self._shape, None
        other._owned, other._layers = self._owned.duplicate(), _templates(self._layers)
        other._block_learner = BlockLearner(other)
        return other

    def network(self, position: SupportsIndex, *, device: Device = "cpu") -> MultilayerGLE:
        """A detached MultilayerGLE holding network `position`'s parameters and state, on `device`."""
        place = range(self._count)[index(position)]
        return MultilayerGLE.from_state_dict(self._checkpoints(_borrowed)[place], device=device)

    def evaluate(self, inputs: PopulationFrames, targets: PopulationFrames, *, dt: float, tau_m: float, tau_r: float,
                 from_rest: bool = False, threads: SupportsIndex | None = None,
                 repeat: SupportsIndex = 1) -> tuple[float, ...]:
        """Each network's mean squared error on its own targets with learning off.

        This is the loss `train` would report with eta=0, from where the
        networks are or, with from_rest=True, from rest. This population's
        weights and traces stay as they are. Each frame lasts `repeat` steps.
        """
        repeat = _repeat(repeat)
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        kept = isinstance(inputs, DeviceChunk) or isinstance(targets, DeviceChunk)
        judged = self._runs_itself()
        if repeat > 1 or judged and not kept:
            sources, wanted, given = self._sequences(inputs, targets)
            if judged and given:
                lessons = self._joined((inputs, targets), (sources, wanted))
                holder, rule = self._still(dt, tau_m, tau_r, threads, repeat * (len(lessons[0]) + len(lessons[1])))
                return tuple(holder.judged(*lessons, not from_rest, repeat, **rule))
            inputs = [_chunk(source, 0, given * repeat, batch, width, repeat) for source in sources]
            targets = [_chunk(target, 0, given * repeat, batch, outputs, repeat) for target in wanted]
        return self._trial(from_rest).train(inputs, targets, dt=dt, tau_m=tau_m, tau_r=tau_r, eta=0.0, threads=threads)

    def predict(self, inputs: PopulationFrames, *, dt: float, tau_m: float, tau_r: float, from_rest: bool = False,
                threads: SupportsIndex | None = None, repeat: SupportsIndex = 1) -> list[memoryview[float]]:
        """Each network's output rates for its own inputs, one (steps, batch, outputs) view per network.

        inputs hold one sequence per network, as `train` takes them. The
        networks run forward on a copy with no error signals and no
        learning, as MultilayerGLE.predict runs one network, so this
        population stays as it is; from_rest=True starts the copy from rest.
        Each frame lasts `repeat` steps.
        """
        repeat = _repeat(repeat)
        batch, width = self._shape[0][:2]
        sources = self._chunks(inputs, width, "inputs")
        given = len(sources[0]) // (batch * width)
        if any(len(source) != given * batch * width for source in sources):
            raise ValueError("every network's inputs must hold the same number of frames")
        if not given:
            raise ValueError("inputs must contain at least one frame")
        runner, from_rest = self._runner(from_rest)
        frames = runner._in_one(inputs, sources, width, "inputs")
        holder, rule = runner._still(dt, tau_m, tau_r, threads, repeat * len(frames))
        rates = holder.answers(frames, not from_rest, repeat, **rule)
        shape, size = rates.shape[1:], rates.nbytes // runner._count  # type: ignore[index]  # every view has a shape
        flat = rates.toreadonly().cast("B")
        return [flat[network * size:(network + 1) * size].cast("f", shape) for network in range(runner._count)]

    def _still(self, dt: float, tau_m: float, tau_r: float, threads: SupportsIndex | None,
               numbers: int) -> tuple[DensePopulation | GPUTraining, LibraryRule]:
        """What runs the networks where they do not learn, and how."""
        time = self._time(dt, tau_m, tau_r)
        if self._owned is None:
            return self._gpu, {**time}  # type: ignore[return-value]  # it has one
        return self._owned.arrays, {**time, "threads": self._threads(threads, numbers)}

    def _runner(self, from_rest: bool) -> tuple[Self, bool]:
        """What runs where the population does not learn, and whether from rest: a copy where a method of the caller's does."""
        if self._runs_itself():
            return self, from_rest
        return self._trial(from_rest), False

    def _trial(self, from_rest: bool) -> Self:
        """A copy to run, from rest or from where the networks are."""
        trial = self.copy()
        if from_rest:
            trial.reset_state()
        return trial

    def _time(self, dt: float, tau_m: float, tau_r: float) -> Dynamics:
        """The step and the time constants, checked."""
        _, dt, tau_m, tau_r, _ = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        for layer in self._layers:
            _check_time_constants(layer, dt)
        return {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}

    def load_state_dicts(self, checkpoints: Iterable[Checkpoint]) -> None:
        """Take checkpoints of networks shaped like these, one per network, staying on this device.

        Networks taken out with `network` before the call keep the replaced
        state.
        """
        restored = type(self).from_state_dicts(checkpoints, device=self._device)
        if (restored._count, restored._shape, restored._activations()) != (self._count, self._shape, self._activations()):
            raise ValueError("the checkpoints differ from this population in count, layer sizes or activations")
        self._owned, self._gpu, self._layers = restored._owned, restored._gpu, restored._layers

    def _activations(self) -> list[Activation]:
        """Every network's layers' activations, network by network."""
        return [layer.activation for layer in self._layers]

    def state_dicts(self) -> list[Checkpoint]:
        """Return one detached checkpoint per network, as MultilayerGLE.state_dict does."""
        return self._checkpoints(list)

    def _checkpoints(self, detach: Callable[[Floats], object]) -> list[Checkpoint]:
        """One checkpoint per network, each buffer detached by `detach` as `_layer_checkpoint` describes."""
        if self._owned is not None:
            # The best pass of a fit may have brought back others.
            for layer, scale in zip(self._layers, self._owned.scales()):
                layer.eta_scale = scale
        entries = [_layer_checkpoint(layer, parts, detach) for layer, parts in zip(self._layers, self._home.snapshot())]
        depth = len(self._shape)
        return [{"version": 1, "steps": steps, **_adam_count(adam_steps),
                 "layers": entries[position * depth:(position + 1) * depth]}
                for position, (steps, adam_steps) in enumerate(map(self._home.taken_by, range(self._count)))]

    @classmethod
    def from_state_dicts(cls, checkpoints: Iterable[Checkpoint], *, device: Device = "cpu") -> Self:
        """Create an independent population from checkpoints produced by state_dicts."""
        return cls((MultilayerGLE.from_state_dict(checkpoint) for checkpoint in checkpoints),
                   device=device)

    def save(self, path: FilePath) -> None:
        """Write every network's checkpoint to `path` as JSON, replacing the file only once it is complete."""
        target = Path(path)
        partial = target.with_name(target.name + ".partial")
        partial.write_text(json.dumps({"version": 1, "networks": self.state_dicts()}, allow_nan=False))
        os.replace(partial, target)

    @classmethod
    def load(cls, path: FilePath, *, device: Device = "cpu") -> Self:
        """A population restored from a file that `save` or `fit` wrote."""
        saved = json.loads(Path(path).read_text())
        if not isinstance(saved, dict) or saved.get("version") != 1 or not isinstance(saved.get("networks"), list):
            raise ValueError(f"{path} does not hold a population that GLEPopulation.save wrote")
        return cls.from_state_dicts(saved["networks"], device=device)

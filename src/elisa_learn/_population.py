"""Networks of one shape trained side by side."""

from __future__ import annotations

from array import array
from functools import partial
from itertools import chain
import json
from operator import attrgetter, index
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, SupportsIndex, overload

from ._callers import Uncopied
from ._layers import _MODEL_PARTS, _borrowed, _layer_checkpoint, _model_part, _sequence_buffer, _templates
from ._network import MultilayerGLE, _adam_count
from ._arguments import (_alignment, _check_time_constants, _eta_scale, _finite_fp32, _step_parameters,
                         _population_thread_count, _weight_keep)
from ._gpu_training._blocks import BlockLearner, train_population_blocks
from ._device_chunk import DeviceChunk, _owned
from ._descent import _descent, _wanted_moments
from ._devices import _check_device
from ._population_fit import PopulationFitting
from ._gpu_training._sequences import train_sequences
from ._history import _fit_history
from ._schedules import foreseeable
from .networks import _native_fit
from .networks._dense_network import WIDE_SEED
from ._workflow import _FITTED_BY, _RUN_BY, _chunk, _fitting_threads, _repeat
from ._live import as_view
from ._network_rule import network_rule
from ._owned import ADAM_STEPS, STEPS, at_home, train_together

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from typing_extensions import Self, Unpack

    from ._gpu_training._gpu import DeviceFrames, GPUTraining
    from ._history import FitHistory
    from ._layers import DenseGLE
    from ._types import (Activation, AlignmentChoice, AlignmentRule, BeforeStep, BlockOptimizer, Boundary,
                         Checkpoint, DescentChoice, DescentRule, Device, Dynamics, FilePath, Floats, Integration, MatrixPrecision,
                         NetworkOptions, ObservedPlan, Optimizer, PopulationFit, PopulationFrames, PopulationMetrics,
                         PopulationSequences, PopulationStep, Schedule, TapePrecision, Timing)
    from .networks._dense_network import Fitted


def _kind(layer: DenseGLE) -> tuple[object, ...]:
    """What a layer's device layout depends on beyond its shape."""
    return (layer.activation, layer.eta_scale, *(_model_part(layer, name) is None for name in _MODEL_PARTS))


def _shared_adam_steps(networks: Iterable[MultilayerGLE]) -> int:
    """The Adam steps that each of the networks has taken, which a GPU counts once for all."""
    taken = sorted(map(attrgetter("_adam_steps"), networks))
    if taken[0] != taken[-1]:
        raise ValueError(f"networks on a GPU share one count of Adam steps, and these have taken {taken[0]} to {taken[-1]}: "
                         "train them on the CPU, or each by itself")
    return taken[0]


class GLEPopulation(Uncopied, PopulationFitting):
    """Independent networks of one shape, each trained on its own data.

    On a GPU every network trains in the same kernel launches, so many
    small networks cost little more than one. On the CPU the networks are
    shared out among threads, and each goes by its own count of steps. On a
    GPU they share the first network's: it picks the noise of Phaseless
    Alignment Learning, and networks that have taken different numbers of
    Adam steps are refused there, as Adam corrects its averages by them.
    """

    _own_copy = "its copy()"

    def __init__(self, networks: Iterable[MultilayerGLE], *, device: Device = "cpu") -> None:
        members = tuple(networks)
        if not members:
            raise ValueError("networks must contain at least one MultilayerGLE")
        _check_device(device)
        if any(member.device != "cpu" for member in members):
            raise ValueError("networks must be CPU networks; the population moves them to its device")
        shapes = [[(layer.batch, layer.inputs, layer.outputs) for layer in member.layers]
                  for member in members]
        if any(shape != shapes[0] for shape in shapes):
            raise ValueError("networks must share one shape: batch size and every layer's width")
        self._device = device
        self._count = len(members)
        self._shape = shapes[0]
        # The networks of a population on the CPU, and the trainer that holds those of one on a GPU.
        self._members: tuple[MultilayerGLE, ...] = ()
        self._gpu: GPUTraining | None = None
        self._layers: tuple[DenseGLE, ...] = ()
        self._block_learner = BlockLearner(self)
        if device != "cpu":
            from ._gpu_training._gpu import GPUTraining
            adam_steps = _shared_adam_steps(members)
            kinds = [[_kind(layer) for layer in member.layers] for member in members]
            if any(kind != kinds[0] for kind in kinds):
                raise ValueError("networks on a GPU must use the same kind of layers: activation, "
                                 "learning-rate scale, own time constants and backward weights")
            for member in members:
                member._validated_state()
            self._gpu = GPUTraining(device, [member.layers for member in members], members[0]._steps, adam_steps)
            # What a checkpoint needs beyond the device state, for every network's layers. Copies,
            # so the caller's networks neither change nor keep their buffers alive through this one.
            self._layers = _templates(layer for member in members for layer in member.layers)
        else:
            self._members = members

    @property
    def _steps(self) -> int:
        """How many steps the first network has taken, or every one of them on a GPU."""
        return self._members[0]._steps if self._gpu is None else self._gpu.counts[STEPS]

    @property
    def _adam_steps(self) -> int:
        """How many of them stepped by Adam."""
        return self._members[0]._adam_steps if self._gpu is None else self._gpu.counts[ADAM_STEPS]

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
        return {"seconds": self._gpu.seconds, "allocated_bytes": self._gpu.held_bytes}

    def reset_state(self) -> None:
        """Start a new trajectory on every network, keeping the weights and biases."""
        if self._gpu is not None:
            self._gpu.reset()
        else:
            for member in self._members:
                member.reset_state()
        self._block_learner.continues = False

    def train(self, inputs: PopulationFrames | DeviceChunk, targets: PopulationFrames | DeviceChunk, *, dt: float,
              tau_m: float, tau_r: float, eta: float, eta_backward: float = 0.0, weight_decay: float = 0.0,
              momentum: float = 0.0, nesterov: bool = False, optimizer: Optimizer = "sgd",
              betas: tuple[float, float] | None = None, epsilon: float | None = None, pal_noise: float = 0.0,
              pal_rate: float = 0.0, pal_decay: float | None = None, pal_seed: SupportsIndex = 0,
              threads: SupportsIndex | None = None) -> tuple[float, ...]:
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
        betas, epsilon and the pal_ settings work as MultilayerGLE.run() describes;
        each network keeps its own moments. Inputs and targets may instead
        both be the DeviceChunks to_device() gives.
        """
        if isinstance(inputs, DeviceChunk) != isinstance(targets, DeviceChunk):
            raise TypeError("inputs and targets must both come from to_device(), or neither")
        if self._gpu is None:
            settings = (dt, tau_m, tau_r, eta, eta_backward, weight_decay, optimizer, momentum, nesterov, epsilon, pal_noise,
                        pal_rate, pal_decay, pal_seed, 0.0)
            return self._train_on_cpu(inputs, targets, betas, settings, threads)
        width, outputs = self._shape[0][1], self._shape[-1][2]
        integration, noise, (momentum, nesterov, adam) = self._settled(
            dt, tau_m, tau_r, eta, eta_backward, weight_decay, (optimizer, momentum, nesterov, betas, epsilon),
            (pal_noise, pal_rate, pal_decay, pal_seed))
        self._start_moments(_wanted_moments(momentum, adam))
        batch = self._shape[0][0]
        frames, wanted = self._packed(inputs, width, "inputs"), self._packed(targets, outputs, "targets")
        steps = len(frames) // (self._count * batch * width)
        if len(wanted) != self._count * steps * batch * outputs:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        losses = self._gpu.run(frames, wanted, array("f"), len(self._shape), True, integration, weight_decay, noise,
                               (momentum, nesterov, adam))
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

    def to_device(self, inputs: PopulationFrames, targets: PopulationFrames) -> tuple[DeviceChunk, DeviceChunk]:
        """Inputs and targets packed once and kept on the population's device, as two DeviceChunks for train().

        They take the shapes train() accepts. On CUDA, ROCm and Metal the
        chunk is then copied to the device once rather than with every call;
        elsewhere it is packed once. A chunk serves any population of this one's shape on
        the same device.
        """
        if isinstance(inputs, DeviceChunk) or isinstance(targets, DeviceChunk):
            raise TypeError("inputs and targets are already kept on a device")
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        frames, wanted = self._packed(inputs, width, "inputs"), self._packed(targets, outputs, "targets")
        steps = len(frames) // (self._count * batch * width)
        if len(wanted) != self._count * steps * batch * outputs:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        kept = ((self._gpu.keep_frames(frames), self._gpu.keep_frames(wanted))
                if self._gpu is not None and self._gpu.keeps_frames() else (_owned(frames), _owned(wanted)))
        return (DeviceChunk(kept[0], self._device, (self._count, steps, batch, width)),
                DeviceChunk(kept[1], self._device, (self._count, steps, batch, outputs)))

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
        if self._gpu is None:
            for member in self._members:
                member._start_moments(names)
            return
        self._gpu.remember(len(names))

    def _refused(self, dt: float) -> NoReturn:
        """Say what is wrong with the first network that the library refuses."""
        for member in self._members:
            member._cpu_bindings(dt, recheck=True)
        self._members[0]._refused(dt)

    def _require_apart(self) -> None:
        """Refuse networks that share a layer, which would have two of them teach the same weights at once."""
        layers = [layer for member in self._members for layer in member._layers]
        if len(set(map(id, layers))) != len(layers):
            raise ValueError("the networks of a population must not share layers to be trained: give it copies")

    def _train_on_cpu(self, inputs: PopulationFrames | DeviceChunk, targets: PopulationFrames | DeviceChunk,
                      betas: tuple[float, float] | None, settings: tuple[Any, ...], threads: SupportsIndex | None,
                      ) -> tuple[float, ...]:
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        frames, wanted = self._packed(inputs, width, "inputs"), self._packed(targets, outputs, "targets")
        steps = len(frames) // (self._count * batch * width)
        if len(wanted) != self._count * steps * batch * outputs:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        chunk = 4 * (len(frames) + len(wanted))
        rule = network_rule(betas, *settings, _population_thread_count(threads, chunk, self._count))
        self._require_apart()
        homes = [at_home(member, 2 if rule.adam else 1 if rule.momentum else 0) for member in self._members]
        losses = train_together(homes, rule, frames, wanted)  # type: ignore[arg-type]  # no chunk of a CPU's is elsewhere
        if losses is None:
            self._refused(rule.dt)
        return tuple(losses)

    @overload
    def _packed(self, values: PopulationFrames, width: int, name: str) -> Floats: ...
    @overload
    def _packed(self, values: PopulationFrames | DeviceChunk, width: int, name: str) -> Floats | DeviceFrames: ...
    def _packed(self, values: PopulationFrames | DeviceChunk, width: int, name: str) -> Floats | DeviceFrames:
        """Every network's chunk in one FP32 buffer, without copying an already packed one."""
        if isinstance(values, DeviceChunk):
            return self._kept_values(values, width, name)
        view = self._packed_view(values, width, name)
        if view is not None:
            return view
        chunks = self._chunks(values, width, name)
        if any(len(chunk) != len(chunks[0]) for chunk in chunks):
            raise ValueError(f"{name} must hold the same number of frames for every network")
        packed = array("f")
        for chunk in chunks:
            packed.frombytes(memoryview(chunk).cast("B"))
        return packed

    def _kept_values(self, chunk: DeviceChunk, width: int, name: str) -> Floats | DeviceFrames:
        """What `chunk` holds, once it is known to fit this population."""
        if chunk.device != self._device:
            raise ValueError(f"{name} are kept on {chunk.device!r}, not on the population's {self._device!r}")
        if chunk.shape[0] != self._count or chunk.shape[2:] != (self._shape[0][0], width):
            raise ValueError(f"{name} were kept with shape {chunk.shape}, which does not fit this population")
        return chunk._values

    def _packed_view(self, values: PopulationFrames, width: int, name: str) -> memoryview[float] | None:
        """A flat view of a (networks, steps, batch, width) FP32 buffer, or None for other input."""
        try:
            view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
        except TypeError:
            return None
        if view.ndim != 4 or view.shape is None:
            return None
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}")
        if view.shape[0] != self._count:
            raise ValueError(f"{name} expects {self._count} networks, received {view.shape[0]}")
        if view.shape[2:] != (self._shape[0][0], width):
            raise ValueError(f"{name} expects shape (networks, steps, {self._shape[0][0]}, {width}), "
                             f"received {view.shape}")
        return view.cast("B").cast("f") if view.c_contiguous else memoryview(view.tobytes()).cast("f")

    @staticmethod
    def _lessons(inputs: memoryview[float], targets: memoryview[float]) -> tuple[PopulationFrames, PopulationFrames]:
        """A chunk in one buffer, as the library takes it."""
        return inputs, targets

    def _sequences(self, inputs: PopulationFrames, targets: PopulationFrames) -> tuple[list[Floats], list[Floats], int]:
        """Each network's packed inputs and targets, and the number of frames they all hold."""
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        sources, wanted = self._chunks(inputs, width, "inputs"), self._chunks(targets, outputs, "targets")
        steps = len(sources[0]) // (batch * width)
        if any(len(source) != steps * batch * width for source in sources) or any(
                len(target) != steps * batch * outputs for target in wanted):
            raise ValueError("every network's inputs and targets must hold the same number of frames")
        return sources, wanted, steps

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
        self._require_apart()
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
            chunk = 4 * self._count * plan["chunk_steps"] * self._shape[0][0] * (self._shape[0][1] + self._shape[-1][2])
            threads = _fitting_threads(settings, lambda given: _population_thread_count(given, chunk, self._count))
            native = threads and _native_fit.native_fit(self, lambda: self._members, epochs, schedule, plan["seed"], steps,
                                                        threads, timing, settings, population=True,
                                                        kept="between" in plan and plan["between"].resume is not None)
        if not native:
            return None
        return partial(native.run, *self._joined(lessons, sequences), validation, **plan)

    def _unkept(self, epochs: int, schedule: Schedule | None, steps: int, timing: Timing, settings: PopulationStep) -> ValueError:
        layers = self._layers or tuple(chain.from_iterable(map(attrgetter("_layers"), self._members)))
        return _native_fit.unkept(self, layers, epochs, schedule, steps, timing, settings)

    def _held_out(self, lessons: tuple[PopulationFrames, PopulationFrames]) -> tuple[Floats, Floats]:
        """Inputs and targets of at least one frame as two flat buffers."""
        *held, count = self._sequences(*lessons)
        if count == 0:
            raise ValueError("targets must contain at least one frame")
        return self._joined(lessons, held)

    def _joined(self, lessons: tuple[PopulationFrames, PopulationFrames],
                sequences: Sequence[Sequence[Floats]]) -> tuple[Floats, Floats]:
        """Inputs and targets as two flat buffers, copied only where they are not one buffer each already."""
        return (self._in_one(lessons[0], sequences[0], self._shape[0][1], "inputs"),
                self._in_one(lessons[1], sequences[1], self._shape[-1][2], "targets"))

    def _in_one(self, values: PopulationFrames, chunks: Sequence[Floats], width: int, name: str) -> Floats:
        """`values`, whose networks' sequences are `chunks`, as one flat buffer."""
        view = self._packed_view(values, width, name)
        if view is not None:
            return view
        flat = array("f")
        for chunk in chunks:
            flat.frombytes(memoryview(chunk).cast("B"))
        return flat

    def _chunks(self, values: PopulationFrames | DeviceChunk, width: int, name: str) -> list[Floats]:
        """One packed FP32 sequence per network."""
        if isinstance(values, DeviceChunk):
            raise TypeError(f"{name} kept by to_device() go to train() only")
        batch = self._shape[0][0]
        flat = self._packed_view(values, width, name)
        if flat is not None:
            size = len(flat) // self._count
            return [flat[position * size:(position + 1) * size] for position in range(self._count)]
        chunks = list(values)  # type: ignore[arg-type]  # a buffer without an iterator is refused as Python says it
        if len(chunks) != self._count:
            raise ValueError(f"{name} expects {self._count} networks, received {len(chunks)}")
        return [_sequence_buffer(chunk, batch, width, f"{name}[{position}]")
                for position, chunk in enumerate(chunks)]

    def set_eta_scale(self, layer: SupportsIndex, scale: float) -> None:
        """Multiply layer `layer`'s learning rate and weight decay by `scale` in every network from now on.

        0 freezes the layer, as MultilayerGLE.set_eta_scale describes.
        """
        depth = len(self._shape)
        position = range(depth)[index(layer)]
        scale = _eta_scale(scale)
        if self._gpu is None:
            for member in self._members:
                member.set_eta_scale(position, scale)
            return
        for network in range(self._count):
            self._layers[network * depth + position].eta_scale = scale
        self._gpu.set_eta_scale(position, scale)

    def copy(self, *, device: Device | None = None) -> Self:
        """An independent population with the same parameters and state, on `device` or this one's."""
        target = self._device if device is None else device
        return type(self).from_state_dicts(self._checkpoints(_borrowed), device=target)

    def network(self, position: SupportsIndex, *, device: Device = "cpu") -> MultilayerGLE:
        """A detached MultilayerGLE holding network `position`'s parameters and state, on `device`."""
        checkpoints = self.state_dicts()
        return MultilayerGLE.from_state_dict(checkpoints[range(len(checkpoints))[position]], device=device)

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
        judged = self._gpu is not None and self._runs_itself()
        if repeat > 1 or judged and not kept:
            sources, wanted, given = self._sequences(inputs, targets)
            if judged and given:
                lessons = self._joined((inputs, targets), (sources, wanted))
                return tuple(self._gpu.judged(  # type: ignore[union-attr]  # it has one
                    *lessons, not from_rest, repeat, **self._time(dt, tau_m, tau_r)))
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
        runner, from_rest = self._runner(from_rest)
        if runner._gpu is None:
            return [member.predict(_chunk(source, 0, given, batch, width), dt=dt, tau_m=tau_m, tau_r=tau_r, from_rest=from_rest,
                                   threads=threads, repeat=repeat) for member, source in zip(runner._members, sources)]
        if not given:
            raise ValueError("inputs must contain at least one frame")
        frames = runner._in_one(inputs, sources, width, "inputs")
        rates = runner._gpu.answers(frames, not from_rest, repeat, **runner._time(dt, tau_m, tau_r))
        shape, size = rates.shape[1:], len(rates.cast("B")) // runner._count
        return [rates.cast("B")[network * size:(network + 1) * size].cast("f", shape) for network in range(runner._count)]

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
        if (restored._count, restored._shape, restored._activations()) != (self._count, self._shape,
                                                                            self._activations()):
            raise ValueError("the checkpoints differ from this population in count, layer sizes or activations")
        self._members, self._gpu = restored._members, restored._gpu
        if restored._gpu is not None:
            self._layers = restored._layers

    def _activations(self) -> list[Activation]:
        """Every network's layers' activations, network by network."""
        if self._gpu is not None:
            return [layer.activation for layer in self._layers]
        return [layer.activation for member in self._members for layer in member.layers]

    def state_dicts(self) -> list[Checkpoint]:
        """Return one detached checkpoint per network, as MultilayerGLE.state_dict does."""
        return self._checkpoints(list)

    def _checkpoints(self, detach: Callable[[Floats], object]) -> list[Checkpoint]:
        """One checkpoint per network, each buffer detached by `detach` as `_layer_checkpoint` describes."""
        if self._gpu is None:
            return [member._checkpoint(detach) for member in self._members]
        entries = [_layer_checkpoint(layer, parts, detach) for layer, parts in zip(self._layers, self._gpu.snapshot())]
        depth = len(self._shape)
        return [{"version": 1, "steps": self._steps, **_adam_count(self._adam_steps),
                 "layers": entries[position * depth:(position + 1) * depth]}
                for position in range(self._count)]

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

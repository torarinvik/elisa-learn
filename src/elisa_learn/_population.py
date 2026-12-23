"""Networks of one shape trained side by side."""
from array import array
from functools import partial
import json
from operator import index
import os
from pathlib import Path
from types import SimpleNamespace

from ._layers import (_ACTIVATIONS, _MODEL_PARTS, _borrowed, _cpu_backend, _layer_checkpoint, _model_part, _record,
                      _sequence_buffer)
from ._network import _PASS_SETTINGS as _NETWORK_PASS_SETTINGS, MultilayerGLE, _adam_count
from ._arguments import (_alignment, _check_time_constants, _eta_scale, _finite_fp32, _step_parameters,
                         _population_thread_count, _weight_keep)
from ._gpu_training._blocks import BlockLearner, train_population_blocks
from ._descent import _descent, _start_entry_moments, _wanted_moments
from ._devices import _check_device
from ._population_fit import PopulationFitting
from ._gpu_training._sequences import train_sequences
from ._schedules import foreseeable
from .networks import _native_fit
from ._workflow import _FITTED_BY, _chunk, _fit_history, _fitting_threads, _repeat, _shuffled_population


# What `train` takes and a pass on a GPU can be told.
_PASS_SETTINGS = _NETWORK_PASS_SETTINGS - {"eta_tau", "vectorized"}


def _owned(values):
    """An FP32 array of `values` that nothing else can change."""
    owned = array("f")
    owned.frombytes(memoryview(values).cast("B"))
    return owned


def _kind(layer):
    """What a layer's device layout depends on beyond its shape."""
    return (layer.activation, layer.eta_scale, *(_model_part(layer, name) is None for name in _MODEL_PARTS))


class DeviceChunk:
    """One chunk of a population's inputs or targets, packed once and kept on its device.

    `GLEPopulation.to_device()` makes them and `train()` takes them in place
    of buffers, so a chunk trained on again and again is packed, and on a GPU
    copied to the device, only once. `shape` is (networks, steps, batch,
    width) and `device` the device that holds the values.
    """

    def __init__(self, values, device, shape):
        self._values, self.device, self.shape = values, device, shape

    def __len__(self):
        return len(self._values)

    def __repr__(self):
        return f"DeviceChunk(shape={self.shape}, device={self.device!r})"


class GLEPopulation(PopulationFitting):
    """Independent networks of one shape, each trained on its own data.

    On a GPU every network trains in the same kernel launches, so many
    small networks cost little more than one. On the CPU the networks are
    shared out among threads. The networks draw the same Phaseless
    Alignment Learning noise, picked by the first network's step count, and
    take the same Adam bias corrections, set by its count of Adam steps.
    """

    def __init__(self, networks, *, device="cpu"):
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
        self._steps = members[0]._steps
        self._adam_steps = members[0]._adam_steps
        self._shape = shapes[0]
        self._members = None
        self._gpu = None
        self._block_learner = BlockLearner(self)
        if device != "cpu":
            from ._gpu_training._gpu import GPUTraining, device_state
            kinds = [[_kind(layer) for layer in member.layers] for member in members]
            if any(kind != kinds[0] for kind in kinds):
                raise ValueError("networks on a GPU must use the same kind of layers: activation, "
                                 "learning-rate scale, own time constants and backward weights")
            states = [device_state(layer, state) for member in members
                      for layer, state in zip(member.layers, member._validated_state())]
            self._gpu = GPUTraining(device, members[0].layers, states,
                                    [_ACTIVATIONS.index(layer.activation) for layer in members[0].layers],
                                    networks=self._count)
            # What a checkpoint needs beyond the device state, for every network's layers. Copies,
            # so the caller's networks neither change nor keep their buffers alive through this one.
            self._layers = [SimpleNamespace(batch=layer.batch, inputs=layer.inputs, outputs=layer.outputs,
                                            activation=layer.activation, tau_m=layer.tau_m, tau_r=layer.tau_r,
                                            eta_scale=layer.eta_scale)
                            for member in members for layer in member.layers]
        else:
            self._members = members

    @classmethod
    def from_widths(cls, count, batch, widths, *, seed=0, device="cpu", **options):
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

    def __len__(self):
        return self._count

    def __repr__(self):
        widths = (self._shape[0][1], *(outputs for _, _, outputs in self._shape))
        return (f"GLEPopulation(networks={self._count}, batch={self._shape[0][0]}, widths={widths}, "
                f"device={self._device!r})")

    @property
    def device(self):
        return self._device

    @property
    def device_metrics(self):
        """GPU execution time for the last chunk, and the device memory the networks' buffers hold now."""
        if self._gpu is None:
            return None
        return {"seconds": self._gpu.seconds, "allocated_bytes": self._gpu.held_bytes}

    def reset_state(self):
        """Start a new trajectory on every network, keeping the weights and biases."""
        self._block_learner.continues = False
        if self._gpu is not None:
            self._gpu.reset()
        else:
            for member in self._members:
                member.reset_state()

    def train(self, inputs, targets, *, dt, tau_m, tau_r, eta, eta_backward=0.0, weight_decay=0.0, momentum=0.0,
              nesterov=False, optimizer="sgd", betas=None, epsilon=None, pal_noise=0.0, pal_rate=0.0,
              pal_decay=None, pal_seed=0, threads=None):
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
        width, outputs = self._shape[0][1], self._shape[-1][2]
        integration, alignment, (momentum, nesterov, adam) = self._settled(
            dt, tau_m, tau_r, eta, eta_backward, weight_decay, (optimizer, momentum, nesterov, betas, epsilon),
            (pal_noise, pal_rate, pal_decay, pal_seed))
        self._start_moments(_wanted_moments(momentum, adam))
        if self._device == "cpu":
            return self._train_on_cpu(inputs, targets, (*integration, momentum, nesterov, adam), alignment,
                                      threads)
        batch = self._shape[0][0]
        frames, wanted = self._packed(inputs, width, "inputs"), self._packed(targets, outputs, "targets")
        steps = len(frames) // (self._count * batch * width)
        if len(wanted) != self._count * steps * batch * outputs:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        losses = self._gpu.run(frames, wanted, array("f"), len(self._shape), batch, steps, True,
                               integration, alignment, (momentum, nesterov, adam))
        self._steps += steps
        self._adam_steps += steps if adam["stepping"] else 0
        return losses if self._count > 1 else (losses,)

    def _settled(self, dt, tau_m, tau_r, eta, eta_backward, weight_decay, descent, alignment):
        """What a call's settings come to, once they are known to be sound: the numbers that every step takes, and the
        settings of alignment and of descent."""
        backward_rate = _finite_fp32(eta_backward, "eta_backward")
        alignment = _alignment(*alignment, self._steps)
        _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
        integration += backward_rate, _weight_keep(integration[3], weight_decay)
        descent = _descent(*descent, self._adam_steps)
        if self._gpu is not None:
            for layer in self._layers:
                _check_time_constants(layer, integration[0])
        return integration, alignment, descent

    def _fit_pass(self, sources, wanted, steps, length, repeat, settings, order, hold):
        """Each network's mean loss over a pass, which a GPU takes in one call unless `train` has to take its
        chunks."""
        losses = None
        if self._gpu is not None and self._fits_natively() and settings.keys() <= _PASS_SETTINGS:
            losses = self._pass_on_gpu(sources, wanted, steps, length, repeat, order, hold, **settings)
        return super()._fit_pass(sources, wanted, steps, length, repeat, settings, order, hold) if losses is None else losses

    def _pass_on_gpu(self, sources, wanted, steps, length, repeat, order, hold, *, dt, tau_m, tau_r, eta,
                     eta_backward=0.0, weight_decay=0.0, momentum=0.0, nesterov=False, optimizer="sgd", betas=None,
                     epsilon=None, pal_noise=0.0, pal_rate=0.0, pal_decay=None, pal_seed=0, threads=None):
        from ._gpu_training._passes import Course, whole_pass
        integration, alignment, descent = self._settled(
            dt, tau_m, tau_r, eta, eta_backward, weight_decay, (optimizer, momentum, nesterov, betas, epsilon),
            (pal_noise, pal_rate, pal_decay, pal_seed))
        self._start_moments(_wanted_moments(descent[0], descent[2]))
        course = Course(list(zip(sources, wanted)), self._shape[0][0], (self._shape[0][1], self._shape[-1][2]), steps,
                        length, repeat, hold, order)
        return whole_pass(self, course, integration, alignment, descent)

    def _fits_natively(self):
        """Whether the library may take a fit's passes. A population with one of a fit's methods of its own is trained
        by those."""
        return type(self) is GLEPopulation and _FITTED_BY.isdisjoint(vars(self))

    def to_device(self, inputs, targets):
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

    def train_blocks(self, inputs, targets, *, block, dt, tau_m, tau_r, eta, boundary="calibrated", forgetting=0.99,
                     whiten=0.0, whiten_cut=None, whiten_band=0.0, weight_decay=0.0, optimizer="sgd", momentum=0.0,
                     nesterov=False, betas=None, epsilon=None, damping=0.1, curvature_decay=0.95, trust=False,
                     probe_seed=0, probe_every=4, damping_floor=0.01, step_bound=0.005, matrix_precision="single",
                     tape_precision="single", curvature_block=0, invert_every=1, first_sample=0, whole_batch=None,
                     before_step=None):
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

    def train_sequences(self, inputs, targets, *, dt, tau_m, tau_r, eta, whiten=0.0, whiten_cut=None, whiten_band=0.0,
                        weight_decay=0.0, optimizer="sgd", momentum=0.0, nesterov=False, betas=None, epsilon=None,
                        damping=0.1, curvature_decay=0.95, probe_seed=0, probe_every=4, damping_floor=0.01,
                        step_bound=0.005, matrix_precision="single", tape_precision="single", curvature_block=0,
                        invert_every=1):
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

    def _start_moments(self, names):
        """Give every network's layers zero moments `names` where they keep none yet."""
        if self._gpu is None:
            for member in self._members:
                member._start_moments(names)
            return
        if all(self._gpu.keeps(name) for name in names):
            return
        checkpoints = self._checkpoints(_borrowed)
        for entry in (entry for checkpoint in checkpoints for entry in checkpoint["layers"]):
            _start_entry_moments(entry, names)
        restored = type(self).from_state_dicts(checkpoints, device=self._device)
        self._gpu, self._layers = restored._gpu, restored._layers

    def _train_on_cpu(self, inputs, targets, integration, alignment, threads):
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        frames, wanted = self._packed(inputs, width, "inputs"), self._packed(targets, outputs, "targets")
        steps = len(frames) // (self._count * batch * width)
        if len(wanted) != self._count * steps * batch * outputs:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        records = [_record(layer, state) for member in self._members
                   for layer, state in zip(member._layers, member._validated_state())]
        models = [model for member in self._members for model in member._models(integration[0])]
        if models and len(models) != len(records):
            raise ValueError("networks must all be plain or all use the same kind of layers")
        losses = array("d", [0.0]) * self._count
        thread_count = _population_thread_count(threads, (len(frames) + len(wanted)) * frames.itemsize, self._count)
        valid = _cpu_backend().train_population(records, models, frames, wanted, losses, self._count, batch,
                                                steps, *integration, alignment, False, thread_count)
        if not valid or any(loss == -1.0 for loss in losses):
            raise ValueError("state and sequence buffers must match layer dimensions")
        self._steps += steps
        self._adam_steps += steps if integration[-1]["stepping"] else 0
        for member in self._members:
            member._steps, member._adam_steps = self._steps, self._adam_steps
        return tuple(losses)

    def _packed(self, values, width, name):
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

    def _kept_values(self, chunk, width, name):
        """What `chunk` holds, once it is known to fit this population."""
        if chunk.device != self._device:
            raise ValueError(f"{name} are kept on {chunk.device!r}, not on the population's {self._device!r}")
        if chunk.shape[0] != self._count or chunk.shape[2:] != (self._shape[0][0], width):
            raise ValueError(f"{name} were kept with shape {chunk.shape}, which does not fit this population")
        return chunk._values

    def _packed_view(self, values, width, name):
        """A flat view of a (networks, steps, batch, width) FP32 buffer, or None for other input."""
        try:
            view = memoryview(values)
        except TypeError:
            return None
        if view.ndim != 4:
            return None
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}")
        if view.shape[0] != self._count:
            raise ValueError(f"{name} expects {self._count} networks, received {view.shape[0]}")
        if view.shape[2:] != (self._shape[0][0], width):
            raise ValueError(f"{name} expects shape (networks, steps, {self._shape[0][0]}, {width}), "
                             f"received {view.shape}")
        return view.cast("B").cast("f") if view.c_contiguous else memoryview(view.tobytes()).cast("f")

    _shuffled_training = staticmethod(_shuffled_population)

    def _sequences(self, inputs, targets):
        """Each network's packed inputs and targets, and the number of frames they all hold."""
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        sources, wanted = self._chunks(inputs, width, "inputs"), self._chunks(targets, outputs, "targets")
        steps = len(sources[0]) // (batch * width)
        if any(len(source) != steps * batch * width for source in sources) or any(
                len(target) != steps * batch * outputs for target in wanted):
            raise ValueError("every network's inputs and targets must hold the same number of frames")
        return sources, wanted, steps

    _library_observes = True

    def _native_fit(self, *fit, **plan):
        """The history of every pass, taken in one call to the library, or None where Python has to take them."""
        take = self._prepared_fit(*fit, **plan)
        return None if take is None else _fit_history(take())

    def _prepared_fit(self, lessons, sequences, steps, epochs, schedule, timing, validation, settings, **plan):
        """A function that has the library take every pass, or None where Python has to take them.

        `take(companions=...)` takes them together with networks elsewhere.
        """
        if not self._fits_natively() or self._gpu is not None or "eta_tau" in settings:
            return None
        if "between" not in plan and not (schedule is None or foreseeable(schedule)):
            return None
        chunk = 4 * self._count * plan["chunk_steps"] * self._shape[0][0] * (self._shape[0][1] + self._shape[-1][2])
        threads = _fitting_threads(settings, lambda given: _population_thread_count(given, chunk, self._count))
        native = threads and _native_fit.native_fit(self, lambda: self._members, epochs, schedule, plan["seed"], steps,
                                                    threads, timing, settings, population=True)
        if not native:
            return None
        if validation is not None:
            *held, count = self._sequences(*validation)
            if count == 0:
                raise ValueError("targets must contain at least one frame")
            validation = self._joined(validation, held)
        frames = self._joined(lessons, sequences)

        return partial(native.run, *frames, validation, **plan)

    def _joined(self, lessons, sequences):
        """Inputs and targets as two flat buffers, copied only where they are not one buffer each already."""
        joined = []
        for values, chunks, width, name in zip(lessons, sequences, (self._shape[0][1], self._shape[-1][2]),
                                               ("inputs", "targets")):
            flat = self._packed_view(values, width, name)
            if flat is None:
                flat = array("f")
                for chunk in chunks:
                    flat.frombytes(memoryview(chunk).cast("B"))
            joined.append(flat)
        return tuple(joined)

    def _chunks(self, values, width, name):
        """One packed FP32 sequence per network."""
        if isinstance(values, DeviceChunk):
            raise TypeError(f"{name} kept by to_device() go to train() only")
        batch = self._shape[0][0]
        flat = self._packed_view(values, width, name)
        if flat is not None:
            size = len(flat) // self._count
            return [flat[position * size:(position + 1) * size] for position in range(self._count)]
        chunks = list(values)
        if len(chunks) != self._count:
            raise ValueError(f"{name} expects {self._count} networks, received {len(chunks)}")
        return [_sequence_buffer(chunk, batch, width, f"{name}[{position}]")
                for position, chunk in enumerate(chunks)]

    def set_eta_scale(self, layer, scale):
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

    def copy(self, *, device=None):
        """An independent population with the same parameters and state, on `device` or this one's."""
        target = self._device if device is None else device
        return type(self).from_state_dicts(self._checkpoints(_borrowed), device=target)

    def network(self, position, *, device="cpu"):
        """A detached MultilayerGLE holding network `position`'s parameters and state, on `device`."""
        checkpoints = self.state_dicts()
        return MultilayerGLE.from_state_dict(checkpoints[range(len(checkpoints))[position]], device=device)

    def evaluate(self, inputs, targets, *, dt, tau_m, tau_r, from_rest=False, threads=None, repeat=1):
        """Each network's mean squared error on its own targets with learning off.

        This is the loss `train` would report with eta=0. It runs on a copy,
        which starts from rest with from_rest=True, so this population's
        weights and traces stay as they are. Each frame lasts `repeat` steps.
        """
        repeat = _repeat(repeat)
        if repeat > 1:
            batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
            sources, wanted, given = self._sequences(inputs, targets)
            inputs = [_chunk(source, 0, given * repeat, batch, width, repeat) for source in sources]
            targets = [_chunk(target, 0, given * repeat, batch, outputs, repeat) for target in wanted]
        trial = self.copy()
        if from_rest:
            trial.reset_state()
        return trial.train(inputs, targets, dt=dt, tau_m=tau_m, tau_r=tau_r, eta=0.0, threads=threads)

    def predict(self, inputs, *, dt, tau_m, tau_r, from_rest=False, threads=None, repeat=1):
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
        sequences = [_chunk(source, 0, given * repeat, batch, width, repeat) for source in sources]
        trial = self.copy()
        if from_rest:
            trial.reset_state()
        if trial._gpu is None:
            return [member.predict(sequence, dt=dt, tau_m=tau_m, tau_r=tau_r, threads=threads)
                    for member, sequence in zip(trial._members, sequences)]
        return trial._predict_on_gpu(sequences, given * repeat, dt, tau_m, tau_r)

    def _predict_on_gpu(self, sequences, steps, dt, tau_m, tau_r):
        """Every network's output rates from one forward run without learning, which changes this population."""
        batch, outputs = self._shape[0][0], self._shape[-1][2]
        _, *integration = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        for layer in self._layers:
            _check_time_constants(layer, integration[0])
        frames = array("f")
        for sequence in sequences:
            frames.frombytes(memoryview(sequence).cast("B"))
        size = steps * batch * outputs
        silence, trajectory = array("f", [0]) * (self._count * size), array("f", [0]) * (self._count * size)
        parameters = (*integration, 0.0, _weight_keep(integration[3], 0.0))
        self._gpu.run(frames, silence, trajectory, len(self._shape) - 1, batch, steps, False, parameters,
                      _alignment(0.0, 0.0, None, 0, self._steps))
        self._steps += steps
        captured = memoryview(trajectory).toreadonly()
        return [captured[network * size:(network + 1) * size].cast("B").cast("f", (steps, batch, outputs))
                for network in range(self._count)]

    def load_state_dicts(self, checkpoints):
        """Take checkpoints of networks shaped like these, one per network, staying on this device.

        Networks taken out with `network` before the call keep the replaced
        state.
        """
        restored = type(self).from_state_dicts(checkpoints, device=self._device)
        if (restored._count, restored._shape, restored._activations()) != (self._count, self._shape,
                                                                            self._activations()):
            raise ValueError("the checkpoints differ from this population in count, layer sizes or activations")
        self._steps, self._members, self._gpu = restored._steps, restored._members, restored._gpu
        self._adam_steps = restored._adam_steps
        if restored._gpu is not None:
            self._layers = restored._layers

    def _activations(self):
        """Every network's layers' activations, network by network."""
        if self._gpu is not None:
            return [layer.activation for layer in self._layers]
        return [layer.activation for member in self._members for layer in member.layers]

    def state_dicts(self):
        """Return one detached checkpoint per network, as MultilayerGLE.state_dict does."""
        return self._checkpoints(list)

    def _checkpoints(self, detach):
        """One checkpoint per network, each buffer detached by `detach` as `_layer_checkpoint` describes."""
        if self._gpu is None:
            return [member._checkpoint(detach) for member in self._members]
        entries = [_layer_checkpoint(layer, parts, detach) for layer, parts in zip(self._layers, self._gpu.snapshot())]
        depth = len(self._shape)
        return [{"version": 1, "steps": self._steps, **_adam_count(self._adam_steps),
                 "layers": entries[position * depth:(position + 1) * depth]}
                for position in range(self._count)]

    @classmethod
    def from_state_dicts(cls, checkpoints, *, device="cpu"):
        """Create an independent population from checkpoints produced by state_dicts."""
        return cls((MultilayerGLE.from_state_dict(checkpoint) for checkpoint in checkpoints),
                   device=device)

    def save(self, path):
        """Write every network's checkpoint to `path` as JSON, replacing the file only once it is complete."""
        target = Path(path)
        partial = target.with_name(target.name + ".partial")
        partial.write_text(json.dumps({"version": 1, "networks": self.state_dicts()}, allow_nan=False))
        os.replace(partial, target)

    @classmethod
    def load(cls, path, *, device="cpu"):
        """A population restored from a file that `save` or `fit` wrote."""
        saved = json.loads(Path(path).read_text())
        if not isinstance(saved, dict) or saved.get("version") != 1 or not isinstance(saved.get("networks"), list):
            raise ValueError(f"{path} does not hold a population that GLEPopulation.save wrote")
        return cls.from_state_dicts(saved["networks"], device=device)

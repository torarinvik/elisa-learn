"""Training on many independent sequences in one call, on a GPU.

Each sequence is one block of block learning with the zero boundary, from
a fresh state, and one update; a population's networks each take their own
sequences in the same launches. Where the backend has the entry for it, the
device takes every sequence in one call: it zeroes the neurons' dynamics
before each, scales each sequence's learning rate by its share, counts
Adam's steps, and runs the Gauss-Newton moves between a block's phases, so
the host's share of the work does not grow with the sequences. Elsewhere
each sequence is a call of its own, which ends the same way. The sequences
come from the host, or the device gathers them from examples it keeps.
"""
from array import array
from ctypes import Structure, addressof, byref, c_float, c_uint, c_void_p, create_string_buffer
from numbers import Real
from weakref import ref

from .._arguments import _finite_fp32, _step_parameters, _weight_keep
from ._blocks import (_CURVATURES, _STEP, _bounds, _check_learns_blocks, _credit_phases,
                      _curvature_block, _inversion_interval, _layer_shapes, _plan, _probe_interval, _settings,
                      _tape_precision)
from ._curvature import DevicePreconditioner
from .._descent import _QUIET_ADAM, _descent, _wanted_moments
from .._layers import _sequence_buffer
from ._native import _View, _view


class _Time(Structure):
    """A call's step and time constants, its learning rate before each sequence's share, and what an update
    multiplies the weights by first, as the backend's `Sequences::Time` lays them out."""
    _fields_ = [("dt", c_float), ("tau_m", c_float), ("tau_r", c_float), ("eta", c_float), ("weight_keep", c_float)]


class _Kept(Structure):
    """The kept examples a call gathers its sequences from, as the backend's `Sequences::Kept` lays them out: none
    where `batches` is empty."""
    _fields_ = [("inputs", c_void_p), ("targets", c_void_p), ("examples", c_uint), ("batches", _View)]


class _Given(Structure):
    """What the host hands a call, as the backend's `Sequences::Given` lays it out."""
    _fields_ = [("inputs", _View), ("signals", _View), ("shares", _View), ("ranges", _View), ("dampings", _View),
                ("kept", _Kept)]


class Packed:
    """Every network's sequences, packed on the host network by network, which a call copies to the device."""

    def __init__(self, frames, wanted, networks, count):
        self.frames, self.wanted, self.networks, self.count = frames, wanted, networks, count

    def given(self):
        """The host's frames and targets, and no kept examples."""
        return (self.frames, self.wanted), None

    def rest(self, first):
        """The sequences from sequence `first` on."""
        return Packed(_from(self.frames, first, self.count, self.networks),
                      _from(self.wanted, first, self.count, self.networks), self.networks, self.count - first)

    def packed(self):
        """The sequences packed on the host: these."""
        return self


class _Schedule(Structure):
    """What a call's curvature steps follow, as the backend's `Sequences::Schedule` lays it out."""
    _fields_ = [("probe_every", c_uint), ("blocks_before", c_uint), ("probes_before", c_uint), ("seed", c_uint),
                ("decay", c_float), ("bound", c_float), ("stale", c_uint), ("resumes", c_uint), ("block", c_uint),
                ("invert_every", c_uint), ("curvature", c_uint)]


class _Outcome(Structure):
    """What a call came to, as the backend's `Sequences::Outcome` lays it out."""
    _fields_ = [("blocks", c_uint), ("probes", c_uint), ("refused", c_uint)]


class _Found(Structure):
    """What a call hands back, as the backend's `Sequences::Found` lays it out."""
    _fields_ = [("losses", _View), ("outcome", _Outcome)]


def train_sequences(model, inputs, targets, *, dt, tau_m, tau_r, eta, whiten, whiten_cut, whiten_band, weight_decay,
                    optimizer, momentum, nesterov, betas, epsilon, damping, curvature_decay, probe_seed, probe_every,
                    damping_floor, step_bound, matrix_precision, tape_precision, curvature_block, invert_every):
    """What `train_sequences` does for the network or population it is called on. Returns one loss per sequence,
    or for a population one per network for each sequence."""
    first, last = model._layers[0], model._layers[-1]
    _check_learns_blocks(model._gpu)
    networks = model._gpu.networks
    frames, sequences, steps = _networks_sequences(inputs, networks, first.batch, first.inputs, "inputs")
    wanted, wanted_sequences, wanted_steps = _networks_sequences(targets, networks, first.batch, last.outputs,
                                                                 "targets")
    if (wanted_sequences, wanted_steps) != (sequences, steps):
        raise ValueError("inputs and targets must hold the same sequences of the same steps")
    return train_source(model, Packed(frames, wanted, networks, sequences), steps, dt=dt, tau_m=tau_m,
                        tau_r=tau_r, eta=eta, whiten=whiten, whiten_cut=whiten_cut, whiten_band=whiten_band,
                        weight_decay=weight_decay, optimizer=optimizer, momentum=momentum, nesterov=nesterov,
                        betas=betas, epsilon=epsilon, damping=damping, curvature_decay=curvature_decay,
                        probe_seed=probe_seed, probe_every=probe_every, damping_floor=damping_floor,
                        step_bound=step_bound, matrix_precision=matrix_precision, tape_precision=tape_precision,
                        curvature_block=curvature_block, invert_every=invert_every)


def train_source(model, source, steps, *, dt, tau_m, tau_r, eta, whiten, whiten_cut, whiten_band, weight_decay,
                 optimizer, momentum, nesterov, betas, epsilon, damping, curvature_decay, probe_seed, probe_every,
                 damping_floor, step_bound, matrix_precision, tape_precision, curvature_block, invert_every):
    """Trains on the sequences `source` holds, of `steps` steps each, as `train_sequences` does."""
    # Nothing here holds the GPU state: starting moments builds it anew, and the old one's device memory goes first.
    first, sequences = model._layers[0], source.count
    base, shares = _rates(eta, sequences)
    options = dict(dt=dt, tau_m=tau_m, tau_r=tau_r, whiten=whiten, whiten_cut=whiten_cut, whiten_band=whiten_band,
                   weight_decay=weight_decay, optimizer=optimizer, momentum=momentum, nesterov=nesterov, betas=betas,
                   epsilon=epsilon, damping=damping, curvature_decay=curvature_decay, probe_seed=probe_seed,
                   probe_every=probe_every, damping_floor=damping_floor, step_bound=step_bound,
                   matrix_precision=matrix_precision, tape_precision=tape_precision, curvature_block=curvature_block,
                   invert_every=invert_every)
    at_once = _in_one_call(model, optimizer, options)
    if not at_once and optimizer not in _CURVATURES:
        return _one_by_one(model, source.packed(), (first.batch, steps), base, shares, options)
    _check_learns_blocks(model._gpu)
    _, *integration = _step_parameters(1, dt, tau_m, tau_r, base)
    time = _Time(*integration[:4], _weight_keep(integration[3], weight_decay))
    settings = _settings(steps, "zero", 1.0, whiten, whiten_cut, whiten_band, integration[0], matrix_precision,
                         rates=_tape_precision(tape_precision, matrix_precision, steps, model._gpu))
    if not at_once:
        packed, rates = source.packed(), _each_rate(base, shares)
        losses = model._block_learner.follow_sequences(packed.frames, packed.wanted, first.batch, steps * sequences,
                                                       integration, settings, _newton_settings(model, options), rates)
        if losses is None:
            return _one_by_one(model, packed, (first.batch, steps), base, shares, options)
        model._steps += steps * sequences
        return tuple(_per_sequence(losses, model._gpu.networks))
    chunk = (source, first.batch, steps * sequences, time)
    if optimizer in _CURVATURES:
        losses = _newton(model, chunk, settings, shares, options)
    else:
        descent = _descent(optimizer, momentum, nesterov, betas, epsilon, model._adam_steps)
        model._start_moments(_wanted_moments(descent[0], descent[2]))
        plan = _plan(settings, _credit_phases(settings) | _STEP, False)
        networks = model._gpu.networks
        found, _ = _device_call(model._gpu, chunk, plan, (shares, _Schedule(), array("f", [0.0]) * networks), descent)
        losses = _per_sequence(found, networks)
        model._adam_steps += sequences if descent[2]["stepping"] else 0
    model._steps += steps * sequences
    model._block_learner.continues = True
    return tuple(losses)


def _networks_sequences(values, networks, batch, width, name):
    """Every network's sequences of `values` as one native FP32 buffer, network by network, with how many
    sequences and steps each network has. A population's values have shape (networks, sequences, steps, batch,
    width), or are one network's values for each network; a C-contiguous FP32 block is read where it lies."""
    if networks == 1:
        return _sequence_of(values, batch, width, name)
    try:
        view = memoryview(values)
    except TypeError:
        view = None
    if view is not None and view.ndim == 5:
        if view.shape[0] != networks or view.shape[3:] != (batch, width):
            raise ValueError(f"{name} expects shape ({networks}, sequences, steps, {batch}, {width}), "
                             f"received {view.shape}")
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}; convert to float32")
        if not view.nbytes:
            raise ValueError(f"{name} must hold at least one sequence of one step")
        return (view.cast("B").cast("f") if view.c_contiguous else array("f", view.tobytes())), *view.shape[1:3]
    joined = array("f")
    shape = None
    count = 0
    for network in values:
        _, sequences, steps = _sequence_of(network, batch, width, f"{name}[{count}]", into=joined)
        if shape is None:
            shape = sequences, steps
        elif shape != (sequences, steps):
            raise ValueError(f"{name} must hold the same sequences of the same steps for every network")
        del network
        count += 1
    if count != networks:
        raise ValueError(f"{name} expects sequences for each of {networks} networks, received {count}")
    return joined, *shape


def _sequence_of(values, batch, width, name, *, into=None):
    """Every sequence of `values`, of shape (sequences, steps, batch, width), as one native FP32 buffer, with how
    many sequences and steps it holds. Append to a population buffer when supplied.
    Otherwise a contiguous FP32 block can be borrowed for the call."""
    try:
        view = memoryview(values)
    except TypeError:
        view = None
    if view is not None and view.ndim == 4:
        if view.shape[2:] != (batch, width):
            raise ValueError(f"{name} expects shape (sequences, steps, {batch}, {width}), received {view.shape}")
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}; convert to float32")
        if not view.nbytes:
            raise ValueError(f"{name} must hold at least one sequence of one step")
        if into is not None:
            into.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
            return into, *view.shape[:2]
        return (view.cast("B").cast("f") if view.c_contiguous else array("f", view.tobytes())), *view.shape[:2]
    # Snapshot before advancing the producer. A population can append
    # directly to its final storage without staging each network separately.
    joined = array("f") if into is None else into
    count = 0
    steps = None
    for sequence in values:
        packed = _sequence_buffer(sequence, batch, width, f"{name}[{count}]", borrow=True)
        length = len(packed) // (batch * width)
        if steps is None:
            steps = length
        if not length or length != steps:
            raise ValueError(f"{name} must hold at least one sequence, and every sequence the same steps, at least one")
        if isinstance(packed, memoryview):
            joined.frombytes(packed.cast("B"))
        else:
            joined.extend(packed)
        del packed, sequence
        count += 1
    if not count:
        raise ValueError(f"{name} must hold at least one sequence")
    return joined, count, steps


def _rates(eta, sequences):
    """The call's learning rate and each sequence's share of it: `eta` with a share of one each, or, for one rate
    per sequence, a rate of one with those as shares."""
    if isinstance(eta, Real):
        return eta, array("f", [1.0]) * sequences
    shares = array("f", (_finite_fp32(rate, "eta") for rate in eta))
    if len(shares) != sequences:
        raise ValueError(f"eta expects one learning rate per sequence, {sequences}, received {len(shares)}")
    return 1.0, shares


def _each_rate(base, shares):
    """Every sequence's own learning rate."""
    return array("d", (_step_parameters(1, 1.0, 1.0, 1.0, base * share)[4] for share in shares))


def _in_one_call(model, optimizer, options):
    """Whether the device takes every sequence in one call: its backend has the entry, and curvature steps keep
    their matrices on the device."""
    if not model._gpu.trains_sequences:
        return False
    if optimizer not in _CURVATURES:
        return True
    return isinstance(model._block_learner.preconditioner(_newton_settings(model, options)), DevicePreconditioner)


def _newton_settings(model, options):
    """What the learner's curvature steps are made from, as `train_blocks` gives it."""
    return {"curvature": options["optimizer"], "damping": options["damping"], "weight_decay": options["weight_decay"],
            "curvature_decay": options["curvature_decay"], "trust": False,
            "seed": options["probe_seed"], "probe_every": _probe_interval(options["probe_every"]),
            "shapes": _layer_shapes(model), "curvature_block": _curvature_block(options["curvature_block"]),
            "invert_every": _inversion_interval(options["invert_every"]),
            **_bounds(options["damping_floor"], options["step_bound"])}


def _one_by_one(model, packed, shape, base, shares, options):
    """Every sequence a call of its own, from a fresh state: the path of backends without the entry, and of
    Gauss-Newton steps whose products the host takes."""
    batch, steps = shape
    widths, networks = (model._layers[0].inputs, model._layers[-1].outputs), model._gpu.networks
    losses = []
    for sequence, share in enumerate(shares):
        model.reset_state()
        frames, wanted = (_sequence_at(values, sequence, len(shares), networks, (steps, batch, width))
                          for values, width in zip((packed.frames, packed.wanted), widths))
        losses.append(model.train_blocks(frames, wanted, block=steps, boundary="zero", forgetting=1.0, trust=False,
                                         **{**options, "eta": base * share}))
    return tuple(losses)


def _sequence_at(values, sequence, sequences, networks, shape):
    """Sequence `sequence` of `sequences` of every network's values, of shape (steps, batch, width) for one
    network, else copied out as (networks, steps, batch, width)."""
    view = memoryview(values).cast("B").cast("f")
    each = len(view) // (networks * sequences)
    if networks == 1:
        return view[sequence * each:(sequence + 1) * each].cast("B").cast("f", shape)
    parts = array("f")
    for network in range(networks):
        first = (network * sequences + sequence) * each
        parts.frombytes(view[first:first + each].cast("B"))
    return memoryview(parts).cast("B").cast("f", (networks, *shape))


def _newton(model, chunk, settings, shares, options):
    """The sequences with curvature steps, on the device. Where an inversion is refused even when the device
    takes it anew with the diagonals raised, the host inverts that network's factors and the device goes on from
    the step it stopped before."""
    gpu, learner = model._gpu, model._block_learner
    preconditioner = learner.preconditioner(_newton_settings(model, options))
    source, batch, steps, time = chunk
    length, sequences = settings["length"], steps // settings["length"]
    plan = _plan(settings, _credit_phases(settings), False)
    losses, first, resumes = [], 0, 0
    while first < sequences:
        # The learner counts a block once its credit is taken, and a resumed block's was taken by the call before.
        credited, probes_before = learner.newton_counts
        schedule = _Schedule(probe_every=_probe_interval(options["probe_every"]), blocks_before=credited - resumes,
                             probes_before=probes_before, seed=options["probe_seed"] % 2**32,
                             decay=options["curvature_decay"], bound=options["step_bound"] or 0.0,
                             stale=int(preconditioner.stale), resumes=resumes,
                             block=preconditioner.curvatures[0].block,
                             invert_every=preconditioner.curvatures[0].invert_every,
                             curvature=_CURVATURES[options["optimizer"]])
        dampings = array("f", (each.damping for each in preconditioner.curvatures))
        rest = (source.rest(first), batch, (sequences - first) * length, time)
        found, outcome = _device_call(gpu, rest, plan, (shares[first:], schedule, dampings), (0.0, False, _QUIET_ADAM))
        taped = outcome.blocks + outcome.refused
        losses += found[resumes * gpu.networks:taped * gpu.networks]
        learner.counted(taped - resumes, outcome.probes)
        preconditioner.drawn(outcome.probes, not outcome.refused)
        if outcome.refused:
            preconditioner.invert(gpu)
        first, resumes = first + outcome.blocks, outcome.refused
    return _per_sequence(losses, gpu.networks)


def _per_sequence(losses, networks):
    """Losses laid out sequence by sequence, network by network within one: as they are for one network, else a
    tuple of each network's loss for each sequence."""
    return losses if networks == 1 else [tuple(losses[at:at + networks]) for at in range(0, len(losses), networks)]


def _from(values, first, sequences, networks):
    """Every network's values from sequence `first` of `sequences` on: a view for one network, else a copy."""
    view = memoryview(values).cast("B").cast("f")
    each = len(view) // networks
    if networks == 1:
        return view[first * each // sequences:]
    parts = array("f")
    for network in range(networks):
        parts.frombytes(view[network * each + first * each // sequences:(network + 1) * each].cast("B"))
    return parts


def _device_call(gpu, chunk, plan, newton, descent, *, replay_width=None, lent=None, collect=None):
    """One call of the device's sequence entry. Returns every block's losses, network by network within a block,
    and what the call came to. A caller that repeats the same chunk and shares passes the same `lent` dictionary,
    which keeps what the call hands the device between calls. With an FP32
    collector, append the losses before releasing the reusable device buffer
    and return the collector in place of a list of Python floats."""
    source, batch, steps, time = chunk
    shares, schedule, dampings = newton
    count = steps // plan.length * gpu.networks
    if lent and lent["gpu"]() is gpu and len(lent["losses"]) == count:
        given, losses, found, error = lent["given"], lent["losses"], lent["found"], lent["error"]
    else:
        (frames, wanted), kept = source.given()
        # Each view with the ctypes object that owns its memory, which stays alive through the call.
        views = [_view(values) for values in (frames, wanted, shares, gpu._dynamic, dampings)]
        given = _Given(*(view for view, _owner in views),
                       _Kept() if kept is None else _Kept(*kept[:3], _View(addressof(kept[3]), len(kept[3]))))
        losses = (c_float * count)()
        found, error = _Found(_View(addressof(losses), count)), create_string_buffer(1024)
        if lent is not None:
            lent.update(gpu=ref(gpu), given=given, losses=losses, found=found, error=error,
                        owners=(views, kept, shares, dampings))
    with gpu._lock:
        gpu._check_state()
        gpu._hold_blocks()
        gpu._set_descent(*descent)
        run = (gpu._library.elisa_gpu_train_sequences if replay_width is None
               else gpu._library.elisa_gpu_train_prediction_replay)
        extra = () if replay_width is None else (replay_width,)
        if not run(gpu._handle, gpu._layout, gpu._layer_count, gpu.networks, batch, steps,
                   byref(time), byref(plan), byref(given), byref(schedule), byref(found), *extra, error, len(error)):
            gpu._failed = True
            raise RuntimeError(error.value.decode(errors="replace"))
        if collect is not None:
            collect.frombytes(memoryview(losses).cast("B"))
            return collect, found.outcome
        return losses[:], found.outcome

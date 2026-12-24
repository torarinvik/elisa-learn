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

from __future__ import annotations

from array import array
from ctypes import Structure, addressof, byref, c_float, c_uint, c_void_p, create_string_buffer
from numbers import Real
from typing import TYPE_CHECKING, Any, SupportsIndex, Union

from .._arguments import _finite_fp32, _step_parameters, _weight_keep
from ._blocks import (_CURVATURES, _STEP, _bounds, _check_learns_blocks, _credit_phases,
                      _curvature_block, _inversion_interval, _layer_shapes, _plan, _probe_interval, _settings,
                      _tape_precision)
from ._curvature import DevicePreconditioner
from .._descent import _QUIET_ADAM, _descent, _wanted_moments
from .._layers import _sequence_buffer
from ._native import _View, _view
from .._live import as_view

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .._types import (BlockOptimizer, CurvatureSettings, DescentRule, Floats, Losses, MatrixPrecision,
                          NetworkSequences, PlanSettings, PopulationSequences, TapePrecision, Trained)
    from ._examples import _Gathered, Given
    from ._gpu import GPUTraining
    from ._trainer import BlockPlan

    # The sequences, their batch, the steps of all of them together, and the time that they take.
    Chunk = tuple[Union["Packed", _Gathered], int, int, "_Time"]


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

    def __init__(self, frames: Floats, wanted: Floats, networks: int, count: int) -> None:
        self.frames, self.wanted, self.networks, self.count = frames, wanted, networks, count

    def given(self) -> Given:
        """The host's frames and targets, and no kept examples."""
        return (self.frames, self.wanted), None

    def rest(self, first: int) -> Packed:
        """The sequences from sequence `first` on."""
        return Packed(_from(self.frames, first, self.count, self.networks),
                      _from(self.wanted, first, self.count, self.networks), self.networks, self.count - first)

    def packed(self) -> Packed:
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


def train_sequences(model: Trained, inputs: PopulationSequences, targets: PopulationSequences, *, dt: float,
                    tau_m: float, tau_r: float, eta: float | Iterable[float], whiten: float, whiten_cut: float | None,
                    whiten_band: float, weight_decay: float, optimizer: BlockOptimizer, momentum: float, nesterov: bool,
                    betas: tuple[float, float] | None, epsilon: float | None, damping: float, curvature_decay: float,
                    probe_seed: SupportsIndex, probe_every: int, damping_floor: float, step_bound: float | None,
                    matrix_precision: MatrixPrecision, tape_precision: TapePrecision, curvature_block: int,
                    invert_every: int) -> tuple[Losses, ...]:
    """What `train_sequences` does for the network or population it is called on. Returns one loss per sequence,
    or for a population one per network for each sequence."""
    first, last = model._layers[0], model._layers[-1]
    networks = _check_learns_blocks(model._gpu).networks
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


def train_source(model: Trained, source: Packed | _Gathered, steps: int, *, dt: float, tau_m: float, tau_r: float,
                 eta: float | Iterable[float], whiten: float, whiten_cut: float | None, whiten_band: float,
                 weight_decay: float, optimizer: BlockOptimizer, momentum: float, nesterov: bool,
                 betas: tuple[float, float] | None, epsilon: float | None, damping: float, curvature_decay: float,
                 probe_seed: SupportsIndex, probe_every: int, damping_floor: float, step_bound: float | None,
                 matrix_precision: MatrixPrecision, tape_precision: TapePrecision, curvature_block: int,
                 invert_every: int) -> tuple[Losses, ...]:
    """Trains on the sequences `source` holds, of `steps` steps each, as `train_sequences` does."""
    # Nothing here holds the GPU state: starting moments builds it anew, and the old one's device memory goes first.
    first, sequences = model._layers[0], source.count
    base, shares = _rates(eta, sequences)
    options: dict[str, Any] = dict(dt=dt, tau_m=tau_m, tau_r=tau_r, whiten=whiten, whiten_cut=whiten_cut, whiten_band=whiten_band,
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
                         rates=_tape_precision(tape_precision, matrix_precision, steps, _check_learns_blocks(model._gpu)))
    if not at_once:
        packed, rates = source.packed(), _each_rate(base, shares)
        losses = model._block_learner.follow_sequences(packed.frames, packed.wanted, first.batch, steps * sequences,
                                                       integration, settings, _newton_settings(model, options), rates)
        if losses is None:
            return _one_by_one(model, packed, (first.batch, steps), base, shares, options)
        model._steps += steps * sequences
        return tuple(_per_sequence(losses, packed.networks))
    chunk = (source, first.batch, steps * sequences, time)
    if optimizer in _CURVATURES:
        losses = _newton(model, chunk, settings, shares, options)
    else:
        descent = _descent(optimizer, momentum, nesterov, betas, epsilon, model._adam_steps)
        model._start_moments(_wanted_moments(descent[0], descent[2]))
        plan = _plan(settings, _credit_phases(settings) | _STEP, False)
        gpu = _check_learns_blocks(model._gpu)
        found, _ = _device_call(gpu, chunk, plan, (shares, _Schedule(), array("f", [0.0]) * gpu.networks), descent)
        losses = _per_sequence(found, gpu.networks)
        model._adam_steps += sequences if descent[2]["stepping"] else 0
    model._steps += steps * sequences
    model._block_learner.continues = True
    return tuple(losses)


def _networks_sequences(values: PopulationSequences, networks: int, batch: int, width: int,
                        name: str) -> tuple[Floats, int, int]:
    """Every network's sequences of `values` as one native FP32 buffer, network by network, with how many
    sequences and steps each network has. A population's values have shape (networks, sequences, steps, batch,
    width), or are one network's values for each network; a C-contiguous FP32 block is read where it lies."""
    if networks == 1:
        return _sequence_of(values, batch, width, name)  # type: ignore[arg-type]  # those of the one network there is
    try:
        view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        view = None
    if view is not None and view.ndim == 5 and view.shape is not None:
        if view.shape[0] != networks or view.shape[3:] != (batch, width):
            raise ValueError(f"{name} expects shape ({networks}, sequences, steps, {batch}, {width}), "
                             f"received {view.shape}")
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}; convert to float32")
        if not view.nbytes:
            raise ValueError(f"{name} must hold at least one sequence of one step")
        packed = view.cast("B").cast("f") if view.c_contiguous else array("f", view.tobytes())
        return packed, view.shape[1], view.shape[2]
    joined = array("f")
    shape: tuple[int, int] = 0, 0
    count = 0
    for network in values:  # type: ignore[union-attr]  # a buffer without an iterator is refused as Python says it
        _, sequences, steps = _sequence_of(network, batch, width, f"{name}[{count}]", into=joined)
        if not count:
            shape = sequences, steps
        elif shape != (sequences, steps):
            raise ValueError(f"{name} must hold the same sequences of the same steps for every network")
        del network
        count += 1
    if count != networks:
        raise ValueError(f"{name} expects sequences for each of {networks} networks, received {count}")
    return joined, shape[0], shape[1]


def _sequence_of(values: NetworkSequences, batch: int, width: int, name: str, *,
                 into: array[float] | None = None) -> tuple[Floats, int, int]:
    """Every sequence of `values`, of shape (sequences, steps, batch, width), as one native FP32 buffer, with how
    many sequences and steps it holds. Append to a population buffer when supplied.
    Otherwise a contiguous FP32 block can be borrowed for the call."""
    try:
        view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        view = None
    if view is not None and view.ndim == 4 and view.shape is not None:
        if view.shape[2:] != (batch, width):
            raise ValueError(f"{name} expects shape (sequences, steps, {batch}, {width}), received {view.shape}")
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}; convert to float32")
        if not view.nbytes:
            raise ValueError(f"{name} must hold at least one sequence of one step")
        if into is not None:
            into.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
            return into, view.shape[0], view.shape[1]
        whole = view.cast("B").cast("f") if view.c_contiguous else array("f", view.tobytes())
        return whole, view.shape[0], view.shape[1]
    # Snapshot before advancing the producer. A population can append
    # directly to its final storage without staging each network separately.
    joined = array("f") if into is None else into
    count = steps = 0
    for sequence in values:  # type: ignore[union-attr]  # a buffer without an iterator is refused as Python says it
        packed = _sequence_buffer(sequence, batch, width, f"{name}[{count}]", borrow=True)
        length = len(packed) // (batch * width)
        if not count:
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


def _rates(eta: float | Iterable[float], sequences: int) -> tuple[float, array[float]]:
    """The call's learning rate and each sequence's share of it: `eta` with a share of one each, or, for one rate
    per sequence, a rate of one with those as shares."""
    if isinstance(eta, Real):
        return eta, array("f", [1.0]) * sequences  # type: ignore[return-value]  # a real number, such as a float
    each: Iterable[float] = eta  # type: ignore[assignment]  # as it is no number
    shares = array("f", (_finite_fp32(rate, "eta") for rate in each))
    if len(shares) != sequences:
        raise ValueError(f"eta expects one learning rate per sequence, {sequences}, received {len(shares)}")
    return 1.0, shares


def _each_rate(base: float, shares: array[float]) -> array[float]:
    """Every sequence's own learning rate."""
    return array("d", (_step_parameters(1, 1.0, 1.0, 1.0, base * share)[4] for share in shares))


def _in_one_call(model: Trained, optimizer: str, options: dict[str, Any]) -> bool:
    """Whether the device takes every sequence in one call: its backend has the entry, and curvature steps keep
    their matrices on the device."""
    if not _check_learns_blocks(model._gpu).trains_sequences:
        return False
    if optimizer not in _CURVATURES:
        return True
    return isinstance(model._block_learner.preconditioner(_newton_settings(model, options)), DevicePreconditioner)


def _newton_settings(model: Trained, options: dict[str, Any]) -> CurvatureSettings:
    """What the learner's curvature steps are made from, as `train_blocks` gives it."""
    return {"curvature": options["optimizer"], "damping": options["damping"], "weight_decay": options["weight_decay"],
            "curvature_decay": options["curvature_decay"], "trust": False,
            "seed": options["probe_seed"], "probe_every": _probe_interval(options["probe_every"]),
            "shapes": _layer_shapes(model), "curvature_block": _curvature_block(options["curvature_block"]),
            "invert_every": _inversion_interval(options["invert_every"]),
            **_bounds(options["damping_floor"], options["step_bound"])}


def _one_by_one(model: Trained, packed: Packed, shape: tuple[int, int], base: float, shares: array[float],
                options: dict[str, Any]) -> tuple[Losses, ...]:
    """Every sequence a call of its own, from a fresh state: the path of backends without the entry, and of
    Gauss-Newton steps whose products the host takes."""
    batch, steps = shape
    widths, networks = (model._layers[0].inputs, model._layers[-1].outputs), packed.networks
    losses = []
    for sequence, share in enumerate(shares):
        model.reset_state()
        frames, wanted = (_sequence_at(values, sequence, len(shares), networks, (steps, batch, width))
                          for values, width in zip((packed.frames, packed.wanted), widths))
        losses.append(model.train_blocks(frames, wanted, block=steps, boundary="zero", forgetting=1.0, trust=False,
                                         **{**options, "eta": base * share}))
    return tuple(losses)


def _sequence_at(values: Floats, sequence: int, sequences: int, networks: int,
                 shape: tuple[int, int, int]) -> memoryview[float]:
    """Sequence `sequence` of `sequences` of every network's values, of shape (steps, batch, width) for one
    network, else copied out as (networks, steps, batch, width)."""
    view = as_view(values).cast("B").cast("f")
    each = len(view) // (networks * sequences)
    if networks == 1:
        return view[sequence * each:(sequence + 1) * each].cast("B").cast("f", shape)
    parts = array("f")
    for network in range(networks):
        first = (network * sequences + sequence) * each
        parts.frombytes(view[first:first + each].cast("B"))
    return memoryview(parts).cast("B").cast("f", (networks, *shape))


def _newton(model: Trained, chunk: Chunk, settings: PlanSettings, shares: array[float],
            options: dict[str, Any]) -> Sequence[Losses]:
    """The sequences with curvature steps, on the device. Where an inversion is refused even when the device
    takes it anew with the diagonals raised, the host inverts that network's factors and the device goes on from
    the step it stopped before."""
    gpu, learner = _check_learns_blocks(model._gpu), model._block_learner
    preconditioner = learner.preconditioner(_newton_settings(model, options))
    source, batch, steps, time = chunk
    length, sequences = settings["length"], steps // settings["length"]
    plan = _plan(settings, _credit_phases(settings), False)
    losses: list[float] = []
    first = resumes = 0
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
            preconditioner.invert(gpu)  # type: ignore[attr-defined]  # the device takes its products, as _in_one_call found
        first, resumes = first + outcome.blocks, outcome.refused
    return _per_sequence(losses, gpu.networks)


def _per_sequence(losses: Sequence[float], networks: int) -> Sequence[Losses]:
    """Losses laid out sequence by sequence, network by network within one: as they are for one network, else a
    tuple of each network's loss for each sequence."""
    return losses if networks == 1 else [tuple(losses[at:at + networks]) for at in range(0, len(losses), networks)]


def _from(values: Floats, first: int, sequences: int, networks: int) -> Floats:
    """Every network's values from sequence `first` of `sequences` on: a view for one network, else a copy."""
    view = as_view(values).cast("B").cast("f")
    each = len(view) // networks
    if networks == 1:
        return view[first * each // sequences:]
    parts = array("f")
    for network in range(networks):
        parts.frombytes(view[network * each + first * each // sequences:(network + 1) * each].cast("B"))
    return parts


def _device_call(gpu: GPUTraining, chunk: Chunk, plan: BlockPlan, newton: tuple[array[float], _Schedule, array[float]],
                 descent: DescentRule, *, replay_width: int | None = None, lent: dict[str, Any] | None = None,
                 collect: array[float] | None = None) -> tuple[Sequence[float], _Outcome]:
    """One call of the device's sequence entry. Returns every block's losses, network by network within a block,
    and what the call came to. A caller that repeats the same chunk and shares passes the same `lent` dictionary,
    which keeps what the call hands the device between calls. With an FP32
    collector, append the losses before releasing the reusable device buffer
    and return the collector in place of a list of Python floats."""
    source, batch, steps, time = chunk
    shares, schedule, dampings = newton
    count = steps // plan.length * gpu.networks
    # What a trainer's networks keep lies elsewhere once they keep more, and its ranges are others then.
    if lent and lent["dynamic"] is gpu._dynamic and len(lent["losses"]) == count:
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
            lent.update(dynamic=gpu._dynamic, given=given, losses=losses, found=found, error=error,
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

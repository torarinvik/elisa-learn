"""Batch expert updates with supplied signals and one native call."""

from __future__ import annotations

from array import array
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import compress
from operator import ne, not_
from struct import pack
from sys import version_info
from typing import TYPE_CHECKING, Any, Final, Union

from .._arguments import _finite_fp32
from .._credit._buffers import _ZERO, flat, zeros
from .._descent import AdamClockColumn, _ADAM_STEP_LIMIT, _wanted_moments
from .._layers import DenseGLE, _ACTIVATIONS, _cpu_backend, _latest_change
from .._network import MultilayerGLE
from ._flat_storage import pack_route_parameters
from ._route_schedule import PackedTrainingRoutes

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from .._types import Floats, LayerModel, LayerRecord, LentRecord, Numbers
    from ._bindings import BoundExperts
    from ._network import ExpertNetwork
    from ._route_schedule import PackedRouteResult

    # Whether all layers are plain; the activation kinds of plain layers and the models of others; the buffers that plain
    # layers leave empty, None where some layer has them otherwise; and the moments that the optimizer needs.
    RouteBinding = tuple[bool, list[Any], Union[list[Floats], None], tuple[str, ...]]
    # An expert whose layers have changed: its place, that of its first layer, and its new records and models.
    RouteUpdate = tuple[int, int, list[LayerRecord], Union[list[LayerModel], None]]
    # Flat routes: the records and the moments they were made for, the library's views, the experts' Adam clocks, the
    # activation kinds, and the binding with its optional buffers held empty.
    FlatRoutes = tuple[list[LayerRecord], tuple[str, ...], LentRecord, Union[AdamClockColumn, None], memoryview[int],
                       tuple[RouteBinding, tuple[memoryview[Any], ...]]]

# Python 3.9 has no slots for data classes.
_SLOTS: Final = {"slots": True} if version_info >= (3, 10) else {}


@dataclass(frozen=True, **_SLOTS)
class TrainingRoute:
    """One batch of rows. Set update=False to accumulate into the next batch."""

    inputs: Numbers
    signals: Numbers
    explore: bool = False
    update: bool = True
    input_signals: bool = False

    def __post_init__(self) -> None:
        # The native binding checks update and explore only after optimizer
        # preparation. input_signals determines the output layout in Python.
        if type(self.explore) is not bool:
            raise TypeError("explore must be a bool")
        if type(self.update) is not bool:
            raise TypeError("update must be a bool")
        if type(self.input_signals) is not bool:
            raise TypeError("input_signals must be a bool")


def _route_buffer(source: Numbers, name: str) -> tuple[Numbers, Floats]:
    values = flat(source, name)
    if values is source:
        # Resuming an iterator can resize an already validated flat array.
        return source, memoryview(source)  # type: ignore  # `source` is an array or a view of FP32 values
    if type(source) is memoryview and source.c_contiguous:
        return source, values
    return values, values


def _pack(routes: Iterable[TrainingRoute], inputs: int, outputs: int) -> tuple[int, list[LentRecord], int, int]:
    shape_error = "all routes must contain the same positive number of complete input and signal rows"
    packed: list[LentRecord] = []
    rows = below_size = updates = 0
    empty = zeros(0)
    # A contiguous memoryview pins its layout. Check contiguity on reuse
    # so a released view still raises. Lists and strided views need fresh
    # snapshots because a generator may mutate them between yields.
    previous_source: Numbers = empty
    previous_target: Numbers = empty
    values: Floats = empty
    signals: Floats = empty
    answers = empty
    gradient: array[float] | None = None
    for route in routes:
        source, target = route.inputs, route.signals
        if source is not previous_source or (type(source) is memoryview and not source.c_contiguous):
            previous_source, values = _route_buffer(source, "inputs")
            if not packed:
                rows = len(values) // inputs
                input_size, output_size = rows * inputs, rows * outputs
            if not rows or len(values) != input_size:
                raise ValueError(shape_error)
        if target is not previous_target or (type(target) is memoryview and not target.c_contiguous):
            previous_target, signals = _route_buffer(target, "signals")
            if len(signals) != output_size:
                raise ValueError(shape_error)
        # Until native training starts, each output is still zero-filled.
        # Copy it to give every requested result independent storage.
        answers = answers[:] if packed else _ZERO * output_size
        below = empty
        if route.input_signals:
            below_size = input_size
            gradient = gradient[:] if gradient is not None else _ZERO * input_size
            below = gradient
        update = route.update
        if update is True:
            updates += 1
        packed.append({"inputs": values, "signals": signals, "answers": answers,
                       "below": below, "explore": route.explore, "update": update})
    if not packed or not packed[-1]["update"]:
        raise ValueError("supply at least one route and end with an update")
    return rows, packed, below_size, updates


def _compact_binding(networks: Iterable[MultilayerGLE], moments: tuple[str, ...]) -> RouteBinding | None:
    activations: list[int] = []
    optional: list[Floats] | None = []
    for network in networks:
        for layer in network._layers:
            if (type(layer) is not DenseGLE or layer.tau_m is not None or layer.tau_r is not None or layer.backward_weights is not None
                    or layer.error_slope is not None or layer.aligned_weights is not None
                    or layer.time_state is not None or layer.time_moments is not None):
                return None
            activations.append(_ACTIVATIONS.index(layer.activation))
            # Keep owners so a later in-place resize cannot bypass the
            # emptiness check before dispatch.
            if optional is not None:
                plasticity = layer.plasticity
                if type(plasticity) is array and plasticity.typecode == "f":
                    if moments:
                        optional.append(plasticity)
                    else:
                        optional.extend((layer.velocity, layer.second_moment, plasticity))
                else:
                    optional = None
    return True, activations, optional, moments


def restore_cleared_moments(team: BoundExperts, moments: tuple[str, ...]) -> None:
    """Locate emptied buffers in the last published layout, including mixed depths."""
    buffers = team._moment_buffers
    # _parts follows the packed layer order and excludes nested teams.
    places = tuple(team._parts)
    starts = [start for _, _, start in team._parts.values()]
    stop = 0
    for index in compress(range(len(buffers)), map(not_, buffers)):
        layer = index // len(moments)
        if layer < stop:
            continue
        place = places[bisect_right(starts, layer) - 1]
        records, _, start = team._parts[place]
        stop = start + len(records)
        team._networks[place]._start_moments(moments)


def refresh_route_binding(team: BoundExperts, updates: Sequence[RouteUpdate]) -> RouteBinding | None:
    """Replace only the edited spans of an unchanged dense layout."""
    binding = team._route_binding
    if binding is None or not binding[0] or len(updates) == len(team._networks):
        return None
    _, activations, optional, moments = binding
    # Reconsider compact training when a previously untracked buffer is replaced.
    if optional is None:
        return None
    activations = activations.copy()
    optional = optional.copy()
    stride = 1 if moments else 3
    for place, start, records, _ in updates:
        replacement = _compact_binding((team._networks[place],), moments)
        if replacement is None:
            return None
        _, kinds, buffers, _ = replacement
        stop = start + len(records)
        activations[start:stop] = kinds
        if buffers is None:
            return None
        optional[stride * start:stride * stop] = buffers
    return True, activations, optional, moments


def _route_binding(team: ExpertNetwork, moments: tuple[str, ...]) -> RouteBinding:
    if team._route_binding is None or team._route_binding[3] != moments:
        binding = _compact_binding(team._networks.values(), moments)
        if binding is None:
            _, models, _ = team._bound()
            binding = False, models, None, moments
        team._route_binding = binding
    return team._route_binding


def _flat_binding(team: ExpertNetwork, moments: tuple[str, ...]) -> RouteBinding:
    binding = _route_binding(team, moments)
    optional = binding[2]
    if optional is None or any(optional):
        raise ValueError("flat routes require experts with plain dense layers and no plasticity gates")
    return binding


def _pin_optional_buffers(binding: RouteBinding) -> tuple[RouteBinding, tuple[memoryview[Any], ...]]:
    """Hold each empty optional buffer of a flat binding at its size.

    Plain layers keep their unused moments and plasticity as empty arrays,
    and an array that exports a buffer cannot be resized. While these views
    live the layers stay plain, so training need not look at every buffer
    on each call.
    """
    return binding, tuple(map(memoryview, binding[2] or ()))


def _kind_column(kinds: Sequence[int]) -> memoryview[int]:
    # Activation::Kind uses usize storage. Use one read-only native-width column.
    return memoryview(pack(f"@{len(kinds)}P", *kinds)).cast("N")  # type: ignore[call-overload]  # typeshed lacks this format


def _router_activations(team: ExpertNetwork, router_layers: list[LayerRecord]) -> memoryview[int] | None:
    """The router's activation kinds for flat routes, or None when a layer is more than plain.

    Every layer edit gives the router new records, so the column is kept for those records.
    """
    known = team._router_activations
    if known is None or known[0] is not router_layers:
        binding = _compact_binding((team.router.network,), ())
        known = team._router_activations = router_layers, None if binding is None else _kind_column(binding[1])
    return known[1]


def _retain_adam_clocks(networks: Iterable[MultilayerGLE]) -> AdamClockColumn | None:
    if any(type(network) is not MultilayerGLE for network in networks):
        return None
    counts = [network._adam_steps for network in networks]
    if any(type(count) is not int or not 0 <= count <= _ADAM_STEP_LIMIT for count in counts):
        return None
    column = AdamClockColumn(counts)
    for position, network in enumerate(networks):
        network._bind_adam_clock(column, position)
    return column


@dataclass(frozen=True, **_SLOTS)
class _RetainedRoutes:
    records: list[LayerRecord]
    binding: RouteBinding
    parameters: object
    clocks: AdamClockColumn | None


@contextmanager
def retain_route_parameters(self: ExpertNetwork) -> Iterator[ExpertNetwork]:
    """Pin separate CPU moment layers for repeated fixed-rate packed calls."""
    self._check_layout_change()
    if self._flat_route_parameters is not None:
        raise ValueError("route parameters are already prepared")
    if self._children or self.router._credit != "reverse":
        raise ValueError("retained routes require dense experts and reverse credit")
    momentum, _, adam = self.router._rule
    moments = _wanted_moments(momentum, adam)
    if not moments:
        raise ValueError("retained moment layers require momentum or Adam")
    records, _, _ = self._bound(moments, defer_models=True)
    binding = _flat_binding(self, moments)
    backend = _cpu_backend()
    bound = backend.retain_routes(records)
    try:
        clocks = _retain_adam_clocks(self._networks.values()) if adam["stepping"] else None
        self._retained_routes = _RetainedRoutes(records, binding, bound, clocks)
        yield self
    finally:
        self._retained_routes = None
        backend.release_routes(bound)


def prepare_flat_routes(self: ExpertNetwork) -> None:
    """Place dense CPU expert state in fixed-size views for packed training.

    Flat training needs plain dense experts and router layers, which may
    differ only in their activations. Reacquire weights, biases and moments
    from the layers afterward. Any outstanding views or arrays keep their
    original storage.
    """
    self._check_layout_change()
    if self._children or self.router._credit != "reverse":
        raise ValueError("flat routes require dense experts and reverse credit")
    if not hasattr(_cpu_backend(), "train_flat_routes_with_workspace"):
        raise RuntimeError("flat routes require a CPU extension with native workspace support")
    momentum, _, adam = self.router._rule
    moments = _wanted_moments(momentum, adam)
    records, _, _ = self._bound(moments, defer_models=True)
    binding = _flat_binding(self, moments)

    old = self._flat_route_parameters
    retained = old[3] if old is not None and old[3] is not None and old[3].valid else None
    if old is not None and old[0] is records and old[1] == moments:
        pins = old[5] if old[5][0] is binding else _pin_optional_buffers(binding)
        if (adam["stepping"] and retained is None) or pins is not old[5]:
            clocks = _retain_adam_clocks(self._networks.values()) if adam["stepping"] and retained is None else old[3]
            self._flat_route_parameters = (*old[:3], clocks, old[4], pins)
        return
    self.router._pace(0.0)
    router_records, router_models = self.router.network._cpu_bindings(1.0)
    if _router_activations(self, router_records) is None:
        raise ValueError("flat routes require a router with plain dense layers")
    if self._bound_at != _latest_change[0]:
        current_records, _, _ = self._bound(moments, defer_models=True)
        if current_records is not records:
            records, binding = current_records, _flat_binding(self, moments)
    layers = [layer for network in self._networks.values() for layer in network._layers]
    before_placement = _latest_change[0]
    flat = pack_route_parameters(layers, records, router_records, router_models, moments)
    records, _, _ = self._bound(moments, defer_models=True)
    # Installing each layer's packed views changes its revision once. Only
    # those replacements preserve the activation tags and optional buffers.
    # Other edits go through the normal binding checks.
    if _latest_change[0] == self._bound_at == before_placement + len(layers):
        self._route_binding = binding
    else:
        binding = _flat_binding(self, moments)
    tags = _kind_column(binding[1])
    if adam["stepping"] and retained is None:
        retained = _retain_adam_clocks(self._networks.values())
    self._flat_route_parameters = records, moments, flat, retained, tags, _pin_optional_buffers(binding)
    self._forward_valid = False


_NO_RATES = memoryview(b"").cast("f")


def train_routes(team: ExpertNetwork, routes: Iterable[TrainingRoute] | PackedTrainingRoutes,
                 eta: float | None) -> PackedRouteResult | list[tuple[array[float], array[float] | None]]:
    if team._children or team.router._credit != "reverse":
        raise ValueError("train_routes requires dense experts and reverse credit")
    packed_routes = isinstance(routes, PackedTrainingRoutes)
    rates = routes._rates if packed_routes else None
    if (eta is None) == (rates is None):
        raise ValueError("supply eta or one learning rate per packed route update")
    result = None
    if packed_routes:
        batch, packed, below, updates, result = routes._bind(team._inputs, team._outputs)
        route_count = len(routes)
    else:
        batch, packed, below, updates = _pack(routes, team._inputs, team._outputs)
        route_count = len(packed)
    team._check_layout_change(training=True)
    backend = _cpu_backend()
    if packed_routes and not hasattr(backend, "train_packed_routes"):
        raise RuntimeError("packed route training requires a CPU extension with packed schedule support")
    router = team.router
    count, kept = len(team.experts), team._choice["kept"]
    places = batch * kept
    rate, decay, momentum, nesterov, adam = router._pace(0.0 if rates is not None or eta is None else eta)
    update: LentRecord = {"eta": rate, "weight_keep": decay, "momentum": momentum, "nesterov": nesterov, "adam": adam}
    moments = _wanted_moments(momentum, adam)
    stepping = adam["stepping"]
    layers, _, layout = team._bound(moments, defer_models=True)
    binding = _route_binding(team, moments)
    compact, configuration, optional, _ = binding
    router_layers, router_models = router.network._cpu_bindings(1.0)
    flat = team._flat_route_parameters
    # Flat storage holds this binding's optional buffers empty; any other is looked at.
    plain = (flat is not None and flat[5][0] is binding) or (optional is not None and not any(optional))
    use_flat = (packed_routes and flat is not None and flat[0] is layers
                and flat[1] == moments and plain)
    router_kinds = _router_activations(team, router_layers) if use_flat else None
    use_flat = router_kinds is not None
    if use_flat or rates is not None:
        entry = "train_flat_routes_with_workspace" if use_flat else "train_packed_routes_scheduled"
        if not hasattr(backend, entry):
            raise RuntimeError("packed training requires native workspace or scheduled rate support")
        if not use_flat:
            layers, configuration, layout = team._bound(moments)
        update = {"base": update, "rates": _NO_RATES if rates is None else rates,
                  "weight_decay": 0.0 if rates is None else _finite_fp32(router._weight_decay, "weight_decay")}
    else:
        entries = ("train_activation_routes", "train_activation_packed_routes") if compact else (
            "train_routes", "train_packed_routes")
        if plain:
            entries = ("train_moment_routes", "train_moment_packed_routes") if moments else (
                "train_sgd_routes", "train_sgd_packed_routes")
        entry = entries[packed_routes]
    column = flat[3] if flat is not None and use_flat and stepping else None
    retained = team._retained_routes
    if retained is not None:
        if retained.records is not layers or retained.binding is not binding or entry != "train_moment_packed_routes":
            raise ValueError("retained routes require unchanged layers and fixed-rate packed training")
        entry = "train_retained_routes"
        column = retained.clocks if stepping else None
    taken = team._taken
    clocks = None
    staged = column.stage(updates) if column is not None else None
    if staged is not None:
        taken, revision = staged
    elif stepping:
        clocks = [network._adam_steps for network in team._networks.values()]
        if max(clocks) > _ADAM_STEP_LIMIT:
            taken = array("I", [min(clock, _ADAM_STEP_LIMIT) for clock in clocks])
        else:
            taken = array("I", clocks)
    # Stage totals and clocks privately until the native call succeeds.
    bound = team._usage_bound + places * route_count
    previous = team._route_usage if bound < (1 << 64) else None
    usage = previous[:] if previous is not None else array("Q", [0]) * count
    experts: LentRecord = {"depths": layout["depths"], "awake": team._awake, "gradients": team._gradients,
               "steps": taken, "usage": usage, "pending": team._route_pending, "active": team._active,
               "nested": team._nested}
    if kept > 1:
        known = team._router_gradient_size
        if known is None or known[0] is not router_layers:
            known = team._router_gradient_size = (
                router_layers, sum(len(layer["weights"]) + len(layer["bias"]) for layer in router_layers))
        size = known[1]
        gradients = team._router_gradients
        if gradients is None or len(gradients) != size:
            gradients = zeros(size)
    else:
        gradients = zeros(0)
    team._forward_valid = False
    team._fit_choice(places)
    if use_flat:
        # Elisa partitions one slab into the grouped, expert and router views.
        size = (places * (team._inputs + 2 * team._outputs + 1 + team._widest)
                + kept * below + batch * (router._neurons + count) + (below if kept > 1 else 0))
        values = team._kept.take("route_workspace", size)
        # A stable team lends the same buffers every call, so its record is reused.
        # Buffers must be the same objects; numbers and timing equal ones.
        settings = (router._timing, batch, team._widest, router._batch, router._threads)
        known = team._flat_work
        if known is None or known[0] is not values or known[1] is not gradients or known[2] != settings:
            known = team._flat_work = (values, gradients, (dict(router._timing), *settings[1:]), {
                **router._timing, "values": values, "router_gradients": gradients, "batch": batch,
                "widest": team._widest, "normalization": router._batch, "threads": router._threads})
        work = known[3]
    else:
        empty = zeros(0)
        take = team._kept.take
        grouped = {"inputs": take("inputs", places * team._inputs),
                   "answers": take("answers", places * team._outputs),
                   "signals": take("signals", places * team._outputs),
                   "below": take("below", kept * below), "worth": take("worth", places)}
        experts["rates"] = take("rates", places * team._widest)
        timing = {**router._timing, "batch": batch, "steps": 1, "threads": router._threads,
                  "fresh": False, "elapsed": empty, "gates": empty}
        work = {"timing": timing, "normalization": router._batch, "rates": take("router_rates", batch * router._neurons),
                "gradients": gradients, "credit": take("router_credit", batch * count),
                "below": take("router_below", below) if kept > 1 else empty}
    # The final step_block clears accumulated gradients. A rejected or
    # interrupted sequence may leave partial gradients, so retire them first.
    team._router_gradients = None
    try:
        train = getattr(backend, entry)
        if use_flat:
            assert flat is not None  # as `use_flat` says
            trained = train(flat[2], flat[4], router_layers, router_kinds, packed, team._choice,
                            experts, work, update, team._seed, team._step)
        else:
            parameters = layers if retained is None else retained.parameters
            trained = train(parameters, configuration, router_layers, router_models, packed, team._choice,
                            grouped, experts, work, update, team._seed, team._step)
        if not trained:
            raise ValueError("native route training rejected the network layout or buffers")
    except BaseException:
        # A later rejected route can leave gradients in any expert's slot.
        # The flat layout still owns the same weights and moment columns.
        if (use_flat and team._flat_route_parameters is flat and team._records is layers
                and team._gradients is experts["gradients"]):
            team._gradients = None
        else:
            team._bound_at = None
            team._gradients = zeros(0)
        raise
    team._router_gradients = gradients
    team._step += route_count
    router.network._steps += route_count
    router.network._block_learner.continues = False
    publish_members = stepping and not (staged is not None and column is not None and column.publish(taken, updates, revision))
    if stepping:
        if publish_members:
            team._taken = taken
        if kept > 1:
            router.network._adam_steps += updates
    if previous is not None and team._route_usage is previous:
        team._route_usage = usage
        team._usage_bound = bound
        counts = None
    else:
        # Preserve a live list even when first requested during dispatch.
        counts = team.usage
    if publish_members or counts is not None:
        changed = usage if previous is None else map(ne, usage, previous)
        for index in compress(range(count), changed):
            if counts is not None:
                counts[index] += usage[index] if previous is None else usage[index] - previous[index]
            if publish_members:
                network = team._networks[index]
                steps = clocks[index] if clocks is not None else 0
                # Carry the portion of the checkpoint clock above the cap.
                network._adam_steps = taken[index] if steps <= _ADAM_STEP_LIMIT else (
                    steps - _ADAM_STEP_LIMIT + taken[index]
                )
    return result if result is not None else [(route["answers"], route["below"] or None) for route in packed]

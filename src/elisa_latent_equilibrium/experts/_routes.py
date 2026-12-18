"""Batch expert updates with supplied signals and one native call."""

from array import array
from dataclasses import dataclass
from operator import sub

from .._credit._buffers import _ZERO, flat, zeros
from .._descent import _ADAM_STEP_LIMIT, _wanted_moments
from .._layers import DenseGLE, _ACTIVATIONS, _cpu_backend


@dataclass(frozen=True, slots=True)
class TrainingRoute:
    """One batch of rows. Set update=False to accumulate into the next batch."""

    inputs: object
    signals: object
    explore: bool = False
    update: bool = True
    input_signals: bool = False


def _pack(routes, inputs, outputs):
    packed = []
    rows = below_size = updates = 0
    empty = zeros(0)
    # Only reuse inputs borrowed unchanged. A generator may
    # mutate and yield a list again, which needs a fresh snapshot each time.
    values = signals = answers = empty
    gradient = None
    for route in routes:
        source, target = route.inputs, route.signals
        if source is not values or target is not signals:
            values = source if type(source) is array and source.typecode == "f" else flat(source, "inputs")
            signals = target if type(target) is array and target.typecode == "f" else flat(target, "signals")
        if not packed:
            rows = len(values) // inputs
            input_size, output_size = rows * inputs, rows * outputs
        if not rows or len(values) != input_size or len(signals) != output_size:
            raise ValueError("all routes must contain the same positive number of complete input and signal rows")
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


def _compact_binding(networks, layers, track_buffers):
    activations = []
    optional = [] if track_buffers else None
    records = iter(layers)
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
                record = next(records)
                plasticity = record["plasticity"]
                if type(plasticity) is array and plasticity.typecode == "f":
                    optional.extend((record["velocity"], record["second_moment"], plasticity))
                else:
                    optional = None
    return True, activations, optional


def refresh_route_binding(team, updates):
    """Replace only the edited spans of an unchanged dense layout."""
    binding = team._route_binding
    if binding is None or not binding[0] or len(updates) == len(team._networks):
        return None
    _, activations, optional = binding
    # Reconsider plain SGD when a previously untracked buffer is replaced.
    if optional is None and not team._moment_names:
        return None
    activations = activations.copy()
    if optional is not None:
        optional = optional.copy()
    for place, start, records, _ in updates:
        replacement = _compact_binding((team._networks[place],), records, optional is not None)
        if replacement is None:
            return None
        _, kinds, buffers = replacement
        stop = start + len(records)
        activations[start:stop] = kinds
        if buffers is None:
            optional = None
        else:
            # Each layer contributes velocity, second moment and plasticity.
            optional[3 * start:3 * stop] = buffers
    return True, activations, optional


def _route_binding(team, layers, moments):
    if team._route_binding is None:
        binding = _compact_binding(team._networks.values(), layers, not moments)
        if binding is None:
            _, models, _ = team._bound()
            binding = False, models, None
        team._route_binding = binding
    return team._route_binding


def train_routes(team, routes, eta):
    if team._children or team.router._credit != "reverse":
        raise ValueError("train_routes requires dense experts and reverse credit")
    batch, packed, below, updates = _pack(routes, team._inputs, team._outputs)
    team._check_layout_change()
    router = team.router
    count, kept = len(team.experts), team._choice["kept"]
    places = batch * kept
    rate, decay, momentum, nesterov, adam = router._pace(eta)
    update = {"eta": rate, "weight_keep": decay, "momentum": momentum, "nesterov": nesterov, "adam": adam}
    moments = _wanted_moments(momentum, adam)
    stepping = adam["stepping"]
    taken = team._taken
    if stepping:
        # Only bias correction saturates. Reuse the native step buffer even
        # when an expert was updated independently between sequences.
        for index, network in team._networks.items():
            steps = network._adam_steps
            taken[index] = steps if steps < _ADAM_STEP_LIMIT else _ADAM_STEP_LIMIT
    layers, _, layout = team._bound(moments, defer_models=True)
    compact, configuration, optional = _route_binding(team, layers, moments)
    router_layers, router_models = router.network._cpu_bindings(1.0)
    take = team._kept.take
    grouped = {"inputs": take("inputs", places * team._inputs), "answers": take("answers", places * team._outputs),
               "signals": take("signals", places * team._outputs), "below": take("below", kept * below),
               "worth": take("worth", places)}
    # Stage native totals privately. A rejected sequence must not publish a
    # partial count. Adam also needs per-call usage for its checkpoint clocks.
    bound = team._usage_bound + places * len(packed)
    previous = team._route_usage if not stepping and bound < (1 << 64) else None
    usage = previous[:] if previous is not None else array("Q", [0]) * count
    experts = {"depths": layout["depths"], "awake": team._awake, "rates": take("rates", places * team._widest),
               "gradients": team._gradients, "steps": taken, "usage": usage,
               "pending": team._route_pending, "active": team._active, "nested": team._nested}
    empty = zeros(0)
    timing = {**router._timing, "batch": batch, "steps": 1, "threads": router._threads,
              "fresh": False, "elapsed": empty, "gates": empty}
    # With one choice the router only runs forward.
    gradients = router_below = empty
    if kept > 1:
        gradients = zeros(sum(len(layer["weights"]) + len(layer["bias"]) for layer in router_layers))
        router_below = take("router_below", below)
    work = {"timing": timing, "normalization": router._batch, "rates": take("router_rates", batch * router._neurons),
            "gradients": gradients, "credit": take("router_credit", batch * count), "below": router_below}
    team._forward_valid = False
    team._fit_choice(places)
    backend = _cpu_backend()
    train = backend.train_activation_routes if compact else backend.train_routes
    if optional is not None and not moments and not any(optional):
        train = backend.train_sgd_routes
    if not train(layers, configuration, router_layers, router_models, packed, team._choice,
                 grouped, experts, work, update, team._seed, team._step):
        raise ValueError("native route training rejected the network layout or buffers")
    team._step += len(packed)
    router.network._steps += len(packed)
    router.network._block_learner.continues = False
    if stepping and kept > 1:
        router.network._adam_steps += updates
    if previous is not None and team._route_usage is previous:
        team._route_usage = usage
        team._usage_bound = bound
    else:
        # A caller holding the public list must keep seeing updates in place.
        counts = team.usage
        # The list may have been requested while the native call was running.
        increments = usage if previous is None else map(sub, usage, previous)
        for index, used in enumerate(increments):
            if not used:
                continue
            counts[index] += used
            if stepping:
                network = team._networks[index]
                steps = network._adam_steps
                # Carry the portion of the checkpoint clock above the cap.
                network._adam_steps = taken[index] if steps <= _ADAM_STEP_LIMIT else (
                    steps - _ADAM_STEP_LIMIT + taken[index]
                )
    return [(route["answers"], route["below"] or None) for route in packed]

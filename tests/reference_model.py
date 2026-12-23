"""A plain-Python statement of one training step, for checking the CPU backend.

Each layer is a dict holding weights (outputs by inputs), bias, the
activation's name, per-neuron time constants, optional backward weights
(inputs by outputs) with their aligned weights, the dynamic state of
every sample, and for a layer that learns its time constants, what that
learning keeps under "time".

Phaseless Alignment Learning draws its noise exactly as the backends do,
from 32-bit integer hashes, so the reference sees the same noise bits.
"""

from __future__ import annotations

from array import array
from math import exp, log, sqrt, tanh
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from elisa_learn._types import Activation


RATE = {
    "linear": lambda potential: potential,
    "tanh": tanh,
    "logistic": lambda potential: 1. / (1. + exp(-potential)),
    "relu": lambda potential: max(potential, 0.),
    "softmax": lambda potential: potential,
    "leaky_relu": lambda potential: potential if potential > 0. else 0.01 * potential,
    "elu": lambda potential: potential if potential > 0. else exp(potential) - 1.,
    "softplus": lambda potential: max(potential, 0.) + log(1. + exp(-abs(potential))),
}
SLOPE = {
    "linear": lambda rate: 1.,
    "tanh": lambda rate: 1. - rate * rate,
    "logistic": lambda rate: rate * (1. - rate),
    "relu": lambda rate: 1. if rate > 0. else 0.,
    "softmax": lambda rate: 1.,
    "leaky_relu": lambda rate: 1. if rate > 0. else 0.01,
    "elu": lambda rate: 1. if rate > 0. else rate + 1.,
    "softplus": lambda rate: 1. - exp(-rate),
}


_WORD = 0xFFFFFFFF
_GOLDEN_RATIO = 0x9E3779B9


def _fp32(value: float) -> float:
    return array("f", [value])[0]


def _mix(value: int) -> int:
    value = ((value ^ (value >> 16)) * 0x7FEB352D) & _WORD
    value = ((value ^ (value >> 15)) * 0x846CA68B) & _WORD
    return value ^ (value >> 16)


def noise_key(seed: int, step: int, layer: int) -> int:
    """The noise stream of one layer's neurons at one step."""
    return _mix((seed + _mix((step + _mix((layer + _GOLDEN_RATIO) & _WORD)) & _WORD)) & _WORD)


def noise_scale(deviation: float) -> float:
    """What one count of a drawn integer is worth, rounded to FP32 as the backends round it."""
    return _fp32(_fp32(deviation) * _fp32(sqrt(3.) / 2**24))


def noise_value(key: int, position: int, scale: float) -> float:
    bits = _mix(key ^ _mix((position + _GOLDEN_RATIO) & _WORD))
    return _fp32((((bits >> 7) | 1) - 2**24) * scale)


def new_layer(batch: int, weights: list[list[float]], activation: Activation, tau_m: list[float], tau_r: list[float],
              backward: list[list[float]] | None, aligned: list[list[float]] | None = None,
              learns_time: bool = False) -> dict[str, Any]:
    outputs, inputs = len(weights), len(weights[0])

    def zeros(width: int) -> list[list[float]]:
        return [[0.] * width for _ in range(batch)]

    if backward is not None and aligned is None:
        aligned = backward
    layer = dict(weights=[row[:] for row in weights], bias=[0.] * outputs, activation=activation,
                 tau_m=list(tau_m), tau_r=list(tau_r), backward=None if backward is None else [row[:] for row in backward],
                 aligned=None if aligned is None else [row[:] for row in aligned],
                 soma=zeros(outputs), error_state=zeros(outputs), rates=zeros(outputs), errors=zeros(outputs),
                 error_slope=zeros(outputs), feedback=zeros(inputs))
    if learns_time:
        # Per sample and neuron: the membrane trace, the two sensitivities and the two credits. Per neuron: Adam's
        # averages for each time constant, and how far the first and the second averages have filled.
        layer["time"] = dict(trace=zeros(outputs), membrane=zeros(outputs), prospective=zeros(outputs),
                             credit_m=zeros(outputs), credit_r=zeros(outputs), tau_m=[[0., 0.] for _ in range(outputs)],
                             tau_r=[[0., 0.] for _ in range(outputs)], filled=[[0., 0.] for _ in range(outputs)])
    return layer


def note_time(layer: dict[str, Any], sample: int, neuron: int, drive: float, dt: float) -> None:
    """Note, before a neuron advances toward `drive`, how its prospective potential moves with each time constant."""
    time, tau_m, tau_r = layer["time"], layer["tau_m"][neuron], layer["tau_r"][neuron]
    slope = (drive - layer["soma"][sample][neuron]) / tau_m
    trace = time["trace"][sample][neuron]
    time["membrane"][sample][neuron] = trace - tau_r * (trace + slope) / tau_m
    time["prospective"][sample][neuron] = slope
    time["trace"][sample][neuron] = trace - dt * (trace + slope) / tau_m


def credit_time(layer: dict[str, Any], sample: int, errors: list[float]) -> None:
    """Credit one sample's neurons with their errors times the sensitivities noted last."""
    time = layer["time"]
    for neuron, error in enumerate(errors):
        time["credit_m"][sample][neuron] = error * time["membrane"][sample][neuron]
        time["credit_r"][sample][neuron] = error * time["prospective"][sample][neuron]


def learn_time_constants(layer: dict[str, Any], eta_tau: float, dt: float, betas: tuple[float, float] = (.9, .999),
                         epsilon: float = 1e-8) -> None:
    """Move each neuron's time constants by Adam on their logarithms, along the batch mean of their credits."""
    time, batch = layer["time"], len(layer["soma"])
    for neuron in range(len(layer["tau_m"])):
        filled = time["filled"][neuron] = [decay * share + 1. - decay for decay, share in zip(betas, time["filled"][neuron])]
        for name, credits in (("tau_m", "credit_m"), ("tau_r", "credit_r")):
            constant = layer[name][neuron]
            descent = constant * sum(time[credits][sample][neuron] for sample in range(batch)) / batch
            first, second = time[name][neuron]
            first = betas[0] * first + (1. - betas[0]) * descent
            second = betas[1] * second + (1. - betas[1]) * descent * descent
            time[name][neuron] = [first, second]
            moved = constant * exp(eta_tau * (first / filled[0]) / ((second / filled[1]) ** .5 + epsilon))
            layer[name][neuron] = min(max(moved, dt), dt * 2 ** 23)


def softmax(potentials: list[float]) -> list[float]:
    highest = max(potentials)
    powers = [exp(potential - highest) for potential in potentials]
    return [power / sum(powers) for power in powers]


def advance_errors(layer: dict[str, Any], sample: int, instantaneous: list[float],
                   dt: float) -> tuple[list[float], list[float]]:
    """Move one sample's error potentials; return them corrected by each time constant."""
    corrected_m, corrected_r = [], []
    for neuron, target in enumerate(instantaneous):
        potential = layer["error_state"][sample][neuron]
        slope = (target - potential) / layer["tau_r"][neuron]
        curvature = (slope - layer["error_slope"][sample][neuron]) / dt
        corrected_m.append(potential - layer["tau_m"][neuron] ** 2 * curvature)
        corrected_r.append(potential - layer["tau_r"][neuron] ** 2 * curvature)
        layer["error_slope"][sample][neuron] = slope
        layer["errors"][sample][neuron] = potential + layer["tau_m"][neuron] * slope
        layer["error_state"][sample][neuron] = potential + dt * slope
    return corrected_m, corrected_r


def advance_potentials(layer: dict[str, Any], sample: int, inputs: list[float], dt: float,
                       noise: Sequence[() | float] = (), learns_time: bool = False) -> None:
    """Advance one sample's potentials; `noise` holds what each neuron's drive receives, if anything."""
    rates = []
    for neuron, row in enumerate(layer["weights"]):
        drive = layer["bias"][neuron] + sum(weight * value for weight, value in zip(row, inputs))
        drive += noise[neuron] if noise else 0.
        if learns_time:
            note_time(layer, sample, neuron, drive, dt)
        potential = layer["soma"][sample][neuron]
        slope = (drive - potential) / layer["tau_m"][neuron]
        rates.append(RATE[layer["activation"]](potential + layer["tau_r"][neuron] * slope))
        layer["soma"][sample][neuron] = potential + dt * slope
    layer["rates"][sample] = softmax(rates) if layer["activation"] == "softmax" else rates


def step_layer(layer: dict[str, Any], inputs: list[list[float]], signals: list[list[float]], supervised: bool,
               dt: float, eta: float, eta_backward: float, alignment: dict[str, Any] | None = None,
               weight_decay: float = 0., momentum: float = 0., adam: dict[str, Any] | None = None,
               nesterov: bool = False, eta_tau: float = 0.) -> float:
    """Step one layer on a batch; return the squared distance from the targets when supervised.

    `alignment` is None without Phaseless Alignment Learning, else what
    `layer_alignment` gives for this layer. Each forward weight is scaled
    by one less eta times weight_decay before its gradient is added. With
    momentum, each forward weight and bias moves along its velocity: the
    velocity times momentum plus the batch's summed gradient, or with
    nesterov along that velocity times momentum plus the gradient. `adam`, a
    dict of betas, epsilon and the Adam step number counted from one, moves
    them by Adam instead, as `adam_direction` describes. A layer that learns
    its time constants moves them at eta_tau, as `learn_time_constants` does.
    """
    batch, outputs, width = len(inputs), len(layer["weights"]), len(layer["weights"][0])
    slope_of = SLOPE[layer["activation"]]
    reads_aligned = alignment is not None and layer["backward"] is not None
    learns_time = eta_tau != 0. and "time" in layer
    squared, corrected, pulls, rate_changes = 0., [], [], []
    for sample in range(batch):
        noise = ([noise_value(alignment["key"], sample * outputs + neuron, alignment["scale"])
                  for neuron in range(outputs)] if alignment is not None and alignment["noisy"] else ())
        earlier = layer["rates"][sample][:]
        if supervised:
            advance_potentials(layer, sample, inputs[sample], dt, noise, learns_time)
            differences = [target - rate for target, rate in zip(signals[sample], layer["rates"][sample])]
            squared += sum(difference * difference for difference in differences)
            instantaneous = [slope_of(rate) * difference
                             for rate, difference in zip(layer["rates"][sample], differences)]
            if learns_time:
                credit_time(layer, sample, instantaneous)
            corrected_m, corrected_r = advance_errors(layer, sample, instantaneous, dt)
        else:
            instantaneous = [slope_of(rate) * signal
                             for rate, signal in zip(layer["rates"][sample], signals[sample])]
            # The signals refer to the step before, whose sensitivities are still noted.
            if learns_time:
                credit_time(layer, sample, instantaneous)
            corrected_m, corrected_r = advance_errors(layer, sample, instantaneous, dt)
            advance_potentials(layer, sample, inputs[sample], dt, noise, learns_time)
        rate_changes.append([now - before for now, before in zip(layer["rates"][sample], earlier)])
        errors = layer["errors"][sample]

        def forward_carry(values: list[float]) -> list[float]:
            return [sum(layer["weights"][neuron][feature] * values[neuron] for neuron in range(outputs))
                    for feature in range(width)]

        if layer["backward"] is None:
            layer["feedback"][sample] = forward_carry(errors)
        else:
            def backward_carry(values: list[float]) -> list[float]:
                return [sum(weight * value for weight, value in zip(row, values)) for row in layer["backward"]]

            layer["feedback"][sample] = backward_carry(errors)
            # With Phaseless Alignment Learning the aligned weights say what the forward weights imply.
            implied = ([sum(weight * value for weight, value in zip(row, corrected_r)) for row in layer["aligned"]]
                       if reads_aligned else forward_carry(corrected_r))
            pulls.append([wanted - carried for wanted, carried in zip(implied, backward_carry(corrected_m))])
        corrected.append(corrected_m)
    keep = 1. - eta * weight_decay
    if momentum or adam:
        layer.setdefault("velocity", [[0.] * width for _ in range(outputs)])
        layer.setdefault("bias_velocity", [0.] * outputs)
    if adam:
        layer.setdefault("second_moment", [[0.] * width for _ in range(outputs)])
        layer.setdefault("bias_second_moment", [0.] * outputs)
    for neuron in range(outputs):
        for feature in range(width):
            gradient = sum(layer["errors"][sample][neuron] * inputs[sample][feature] for sample in range(batch))
            if adam:
                layer["weights"][neuron][feature] = layer["weights"][neuron][feature] * keep + eta * adam_direction(
                    layer["velocity"][neuron], layer["second_moment"][neuron], feature, gradient / batch, adam)
                continue
            if "velocity" in layer:
                layer["velocity"][neuron][feature] = momentum * layer["velocity"][neuron][feature] + gradient
                gradient = momentum * layer["velocity"][neuron][feature] + gradient if nesterov else \
                    layer["velocity"][neuron][feature]
            layer["weights"][neuron][feature] = layer["weights"][neuron][feature] * keep + eta / batch * gradient
        gradient = sum(layer["errors"][sample][neuron] for sample in range(batch))
        if adam:
            layer["bias"][neuron] += eta * adam_direction(layer["bias_velocity"], layer["bias_second_moment"], neuron,
                                                          gradient / batch, adam)
            continue
        if "bias_velocity" in layer:
            layer["bias_velocity"][neuron] = momentum * layer["bias_velocity"][neuron] + gradient
            velocity = layer["bias_velocity"][neuron]
            gradient = momentum * velocity + gradient if nesterov else velocity
        layer["bias"][neuron] += eta / batch * gradient
    if layer["backward"] is not None:
        for feature in range(width):
            for neuron in range(outputs):
                layer["backward"][feature][neuron] += eta_backward / batch * sum(
                    pulls[sample][feature] * corrected[sample][neuron] for sample in range(batch))
    if alignment is not None and reads_aligned and alignment["input_key"] is not None:
        learn_aligned(layer, alignment, rate_changes)
    if learns_time:
        learn_time_constants(layer, eta_tau, dt)
    return squared


def adam_direction(first: list[float], second: list[float], position: int, gradient: float,
                   adam: dict[str, Any]) -> float:
    """Adam's step for one parameter before the learning rate, which updates both its moments.

    Both moments take the batch's mean gradient, and the first, corrected
    for starting at zero, is divided by the root of the corrected second.
    """
    first_decay, second_decay = adam["betas"]
    first[position] = first_decay * first[position] + (1. - first_decay) * gradient
    second[position] = second_decay * second[position] + (1. - second_decay) * gradient * gradient
    corrected_first = first[position] / (1. - first_decay ** adam["step"])
    corrected_second = second[position] / (1. - second_decay ** adam["step"])
    return corrected_first / (corrected_second ** .5 + adam["epsilon"])


def learn_aligned(layer: dict[str, Any], alignment: dict[str, Any], rate_changes: list[list[float]]) -> None:
    """Move the aligned weights toward the batch correlation of input noise and rate change, less their decay."""
    batch, width = len(rate_changes), len(layer["aligned"])
    input_noise = [[noise_value(alignment["input_key"], sample * width + feature, alignment["scale"])
                    for feature in range(width)] for sample in range(batch)]
    for feature, row in enumerate(layer["aligned"]):
        for neuron, weight in enumerate(row):
            correlation = sum(input_noise[sample][feature] * rate_changes[sample][neuron] for sample in range(batch))
            row[neuron] = weight + alignment["rate"] * (correlation / batch - alignment["decay"] * weight)


def layer_alignment(layers: list[dict[str, Any]], position: int, deviation: float, rate: float, decay: float, seed: int,
                    step: int) -> dict[str, Any]:
    """What Phaseless Alignment Learning gives layer `position` at absolute step `step`."""
    noisy = position + 1 < len(layers) and layers[position + 1]["backward"] is not None
    return dict(scale=noise_scale(deviation), rate=rate, decay=decay, noisy=noisy,
                key=noise_key(seed, step, position),
                input_key=noise_key(seed, step, position - 1) if position else None)


def step_network(layers: list[dict[str, Any]], inputs: list[list[float]], signals: list[list[float]], supervised: bool,
                 dt: float, eta: float, eta_backward: float, alignment: dict[str, Any] | None = None,
                 weight_decay: float = 0., momentum: float = 0., adam: dict[str, Any] | None = None,
                 nesterov: bool = False, eta_tau: float = 0.) -> float:
    """Step every layer in turn; return the mean squared error when the last one is supervised.

    `alignment` is None, or a dict of deviation, rate, decay, seed and the
    absolute step, which turns on Phaseless Alignment Learning.
    """
    squared = 0.
    for position, layer in enumerate(layers):
        is_last = position + 1 == len(layers)
        upstream = inputs if position == 0 else layers[position - 1]["rates"]
        downstream = signals if is_last else [row[:] for row in layers[position + 1]["feedback"]]
        settings = None if alignment is None else layer_alignment(layers, position, **alignment)
        squared = step_layer(layer, upstream, downstream, supervised and is_last, dt, eta, eta_backward, settings,
                             weight_decay, momentum, adam, nesterov, eta_tau)
    return squared / (len(inputs) * len(layers[-1]["weights"]))

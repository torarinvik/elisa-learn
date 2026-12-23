"""The library's dense GLE training step written in PyTorch, for comparing results and speed.

Every network is a stack of dense layers stepped as MultilayerGLE steps them:
each layer advances its somatic and error potentials, sends its errors back
through its weights, and moves its weights and bias by plain descent,
momentum or Adam. A population of networks of one shape is trained as one
tensor per quantity, the networks along the first axis, so a single network
is a population of one.

Only layers that take the call's time constants and carry errors back through
their transposed weights are written here, which is every layer the benchmarks
build. PyTorch is needed only by this file, the benchmark comparison and the
test that checks this file against the library; the library never imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Activation, Checkpoint, Device

# What each activation makes of a potential, and its slope given the rate it made.
RATE = {"linear": lambda potential: potential, "tanh": torch.tanh, "logistic": torch.sigmoid,
        "relu": torch.relu}
SLOPE = {"linear": lambda rate: 1.0, "tanh": lambda rate: 1.0 - rate * rate,
         "logistic": lambda rate: rate * (1.0 - rate), "relu": lambda rate: (rate > 0).to(rate.dtype)}
# The buffers every layer keeps, as a checkpoint names them.
STATE = ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback")


@dataclass(frozen=True)
class Settings:
    """What one call of MultilayerGLE.train takes, in the library's names and defaults."""
    dt: float
    tau_m: float
    tau_r: float
    eta: float
    weight_decay: float = 0.0
    momentum: float = 0.0
    nesterov: bool = False
    optimizer: str = "sgd"
    betas: tuple = (0.9, 0.999)
    epsilon: float = 1e-8

    @property
    def keeps_moments(self) -> bool:
        """Whether each forward weight and bias keeps a velocity or first moment."""
        return self.optimizer == "adam" or self.momentum != 0.0


def advance_potentials(layer: dict[str, torch.Tensor], upstream: torch.Tensor, activation: Activation,
                       settings: Settings) -> tuple[torch.Tensor, torch.Tensor]:
    """The layer's somatic potentials one step on, and the rates they give."""
    drive = torch.baddbmm(layer["bias"].unsqueeze(1), upstream, layer["weights"].transpose(1, 2))
    slope = (drive - layer["soma"]) / settings.tau_m
    rates = RATE[activation](layer["soma"] + settings.tau_r * slope)
    return layer["soma"] + settings.dt * slope, rates


def descend(layer: dict[str, torch.Tensor], gradient: torch.Tensor, bias_gradient: torch.Tensor, batch: int,
            settings: Settings, adam_step: torch.Tensor) -> dict[str, torch.Tensor]:
    """The forward weights and bias after one step of the settings' optimizer, with their moments.

    `gradient` and `bias_gradient` are summed over the batch.
    """
    keep = 1.0 - settings.eta * settings.weight_decay
    if settings.optimizer == "adam":
        first_decay, second_decay = settings.betas
        first_correction = 1.0 - torch.pow(first_decay, adam_step)
        second_correction = 1.0 - torch.pow(second_decay, adam_step)

        def adam(parameter: torch.Tensor, first: torch.Tensor, second: torch.Tensor, summed: torch.Tensor,
                 scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mean = summed / batch
            first = first_decay * first + (1.0 - first_decay) * mean
            second = second_decay * second + (1.0 - second_decay) * mean * mean
            direction = (first / first_correction) / (torch.sqrt(second / second_correction) + settings.epsilon)
            return parameter * scale + settings.eta * direction, first, second

        weights, velocity, second_moment = adam(layer["weights"], layer["velocity"], layer["second_moment"],
                                                gradient, keep)
        bias, bias_velocity, bias_second_moment = adam(layer["bias"], layer["bias_velocity"],
                                                       layer["bias_second_moment"], bias_gradient, 1.0)
        return dict(weights=weights, bias=bias, velocity=velocity, bias_velocity=bias_velocity,
                    second_moment=second_moment, bias_second_moment=bias_second_moment)
    step = settings.eta / batch
    if not settings.momentum:
        return dict(weights=layer["weights"] * keep + step * gradient, bias=layer["bias"] + step * bias_gradient)

    def momentum(velocity: torch.Tensor, summed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        velocity = settings.momentum * velocity + summed
        return velocity, settings.momentum * velocity + summed if settings.nesterov else velocity

    velocity, direction = momentum(layer["velocity"], gradient)
    bias_velocity, bias_direction = momentum(layer["bias_velocity"], bias_gradient)
    return dict(weights=layer["weights"] * keep + step * direction, bias=layer["bias"] + step * bias_direction,
                velocity=velocity, bias_velocity=bias_velocity)


def step_layer(layer: dict[str, torch.Tensor], upstream: torch.Tensor, downstream: torch.Tensor, supervised: bool,
               activation: Activation, settings: Settings,
               adam_step: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
    """One layer stepped on a batch: its new buffers, and each network's summed squared error if supervised.

    `upstream` holds the rates or inputs it reads, `downstream` the targets
    of a supervised layer or the feedback the next layer sent the step before.
    """
    slope_of = SLOPE[activation]
    if supervised:
        soma, rates = advance_potentials(layer, upstream, activation, settings)
        differences = downstream - rates
        squared = differences.square().sum(dim=(1, 2))
        instantaneous = slope_of(rates) * differences
    else:
        instantaneous = slope_of(layer["rates"]) * downstream
        soma, rates = advance_potentials(layer, upstream, activation, settings)
        squared = None
    error_slope = (instantaneous - layer["error_state"]) / settings.tau_r
    errors = layer["error_state"] + settings.tau_m * error_slope
    feedback = torch.bmm(errors, layer["weights"])
    gradient = torch.bmm(errors.transpose(1, 2), upstream)
    descended = descend(layer, gradient, errors.sum(dim=1), upstream.shape[1], settings, adam_step)
    return dict(layer, soma=soma, rates=rates, errors=errors, feedback=feedback,
                error_state=layer["error_state"] + settings.dt * error_slope, **descended), squared


def train_step(layers: list[dict[str, torch.Tensor]], inputs: torch.Tensor, targets: torch.Tensor,
               adam_step: torch.Tensor, *, activations: tuple[Activation, ...], settings: Settings,
               supervised: bool) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor | None]:
    """Every layer stepped in turn: the new layers, and each network's mean squared error if supervised."""
    stepped, squared = [], None
    for position, layer in enumerate(layers):
        is_last = position + 1 == len(layers)
        upstream = inputs if position == 0 else stepped[-1]["rates"]
        downstream = targets if is_last else layers[position + 1]["feedback"]
        layer, squared = step_layer(layer, upstream, downstream, supervised and is_last, activations[position],
                                    settings, adam_step)
        stepped.append(layer)
    loss = None if squared is None else squared / (inputs.shape[1] * targets.shape[2])
    return stepped, loss


class TorchGLE:
    """Networks of one shape, built from MultilayerGLE checkpoints, as float32 tensors on one device."""

    def __init__(self, checkpoints: list[Checkpoint], *, device: Device = "cpu") -> None:
        checkpoints = list(checkpoints)
        first = checkpoints[0]["layers"]
        for layer in first:
            if any(name in layer for name in ("tau_m", "tau_r", "backward_weights")):
                raise ValueError("only layers that take the call's time constants and carry errors back through "
                                 "their transposed weights are written here")
        self.device = torch.device(device)
        self.activations = tuple(layer.get("activation", "linear") for layer in first)
        self.adam_steps = checkpoints[0].get("adam_steps", 0)
        self.layers = [self._stacked([checkpoint["layers"][position] for checkpoint in checkpoints])
                       for position in range(len(first))]
        self._steps = {}

    def _stacked(self, entries: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """One layer of every network: each buffer stacked along a first axis of networks."""
        shape = entries[0]
        batch, inputs, outputs = shape["batch"], shape["inputs"], shape["outputs"]
        shapes = dict(weights=(outputs, inputs), bias=(outputs,), soma=(batch, outputs),
                      error_state=(batch, outputs), rates=(batch, outputs), errors=(batch, outputs),
                      feedback=(batch, inputs))
        layer = {name: torch.tensor([entry[name] for entry in entries], dtype=torch.float32,
                                    device=self.device).reshape(len(entries), *shapes[name])
                 for name in STATE}
        # A checkpoint keeps each moment as one buffer, the weights' first and the bias's after them.
        for name in ("velocity", "second_moment"):
            if entries[0].get(name):
                flat = torch.tensor([entry[name] for entry in entries], dtype=torch.float32, device=self.device)
                layer[name] = flat[:, :outputs * inputs].reshape(len(entries), outputs, inputs)
                layer[f"bias_{name}"] = flat[:, outputs * inputs:]
        return layer

    def weights(self, network: int) -> list[tuple[list[float], list[float]]]:
        """Each layer's weights and bias of one network, as flat lists in checkpoint order."""
        return [(layer["weights"][network].flatten().tolist(), layer["bias"][network].tolist())
                for layer in self.layers]

    def _start_moments(self, settings: Settings) -> None:
        """Zero moments for the settings' optimizer where the layers keep none yet."""
        names = (("velocity", "weights"), ("bias_velocity", "bias"))
        if settings.optimizer == "adam":
            names += (("second_moment", "weights"), ("bias_second_moment", "bias"))
        for layer in self.layers:
            for name, parameter in names if settings.keeps_moments else ():
                layer.setdefault(name, torch.zeros_like(layer[parameter]))

    def step_function(self, settings: Settings, supervised: bool,
                      compile_mode: str | None = None) -> Callable[..., Any]:
        """The step for these settings, compiled by torch.compile in `compile_mode` unless it is None."""
        key = (settings, supervised, compile_mode)
        if key not in self._steps:
            step = partial(train_step, activations=self.activations, settings=settings, supervised=supervised)
            self._steps[key] = step if compile_mode is None else torch.compile(step, mode=compile_mode)
        return self._steps[key]

    def train(self, inputs: torch.Tensor, targets: torch.Tensor, settings: Settings, *, supervised: bool = True,
              compile_mode: str | None = None) -> torch.Tensor | None:
        """Train on a chunk of shape (networks, steps, batch, width) and return each network's mean loss.

        The loss stays on the device, so nothing waits for the device here.
        """
        self._start_moments(settings)
        step = self.step_function(settings, supervised, compile_mode)
        steps = inputs.shape[1]
        first = self.adam_steps if settings.optimizer == "adam" else 0
        counts = torch.arange(first + 1, first + steps + 1, dtype=torch.float32, device=self.device)
        total = None
        for position in range(steps):
            self.layers, loss = step(self.layers, inputs[:, position], targets[:, position], counts[position])
            total = loss if total is None or loss is None else total + loss
        self.adam_steps += steps if settings.optimizer == "adam" else 0
        return None if total is None else total / steps

    def graphed(self, inputs: torch.Tensor, targets: torch.Tensor, settings: Settings, *,
                compile_mode: str | None = None) -> Callable[[], torch.Tensor]:
        """A CUDA graph of one whole chunk, which trains these networks each time it is called.

        The graph reads `inputs` and `targets` where they are, so new data is
        copied into them, and updates the layers in place. Capturing it leaves
        the networks as they were. Calling it returns the loss tensor it overwrites.
        """
        self._start_moments(settings)
        step = self.step_function(settings, True, compile_mode)
        steps, adam = inputs.shape[1], settings.optimizer == "adam"
        first = self.adam_steps if adam else 0
        # Each step's Adam step number, which every replay moves on by a chunk.
        counts = torch.arange(first + 1, first + steps + 1, dtype=torch.float32, device=self.device)
        loss = torch.zeros(inputs.shape[0], device=self.device)

        def chunk() -> None:
            loss.zero_()
            for position in range(steps):
                stepped, step_loss = step(self.layers, inputs[:, position], targets[:, position], counts[position])
                for layer, new in zip(self.layers, stepped):
                    for name, value in new.items():
                        layer[name].copy_(value)
                loss.add_(step_loss)
            loss.div_(steps)
            counts.add_(steps if adam else 0)

        saved = [{name: value.clone() for name, value in layer.items()} for layer in self.layers]
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                chunk()
        torch.cuda.current_stream(self.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            chunk()
        for layer, kept in zip(self.layers, saved):
            for name, value in kept.items():
                layer[name].copy_(value)
        counts.copy_(torch.arange(first + 1, first + steps + 1, dtype=torch.float32, device=self.device))

        # The graph reads and writes every buffer it captured, so the replay keeps each of them alive.
        def replay(captured: tuple[Any, ...] = (graph, counts, loss, inputs, targets)) -> torch.Tensor:
            captured[0].replay()
            self.adam_steps += steps if adam else 0
            return loss
        return replay

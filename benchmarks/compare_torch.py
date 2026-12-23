"""Time the library against the same training step in PyTorch, eager and compiled, on each device.

Run with python -m benchmarks.compare_torch cpu cuda after building the extension, in an
environment that has PyTorch. Every implementation gets identical networks and data. After a
discarded warm-up chunk, each round times one chunk of every implementation in turn, so a load
that comes and goes on a shared host falls on all of them alike. Wall time is per step; GPU time
is what the device spent on the chunk, from the library's metrics or from CUDA events around
PyTorch's. Each case ends with how far PyTorch's weights moved from the library's.
"""

from __future__ import annotations

import argparse
from array import array
import os
import platform
from random import Random
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE
from benchmarks.torch_reference import Settings, TorchGLE

if TYPE_CHECKING:
    from collections.abc import Sequence

    from elisa_learn._types import Checkpoint, Device

DYNAMICS: dict[str, Any] = dict(dt=.25, tau_m=2., tau_r=1., eta=1e-4)
OPTIMIZERS = {"plain": {}, "momentum": dict(momentum=.9), "adam": dict(optimizer="adam")}
# The single networks of benchmarks/devices.py and the populations of benchmarks/population.py.
DENSE = ((2, (2, 3, 1), 128), (32, (256, 384, 64), 32), (128, (512, 768, 128), 12))
SWEEP = tuple((batch, (256, 384, 64), 32) for batch in (1, 2, 4, 8, 16, 32, 64))
POPULATIONS = ((16, (8, 16, 4), 64), (100, (1, 8, 8, 8, 8, 8, 8, 10), 32))
NETWORK_COUNTS = (1, 4, 16, 64, 256)


def network(random: Random, batch: int, widths: Sequence[int]) -> MultilayerGLE:
    return MultilayerGLE(DenseGLE(batch, width, outputs, [random.uniform(-.05, .05) for _ in range(width * outputs)])
                         for width, outputs in zip(widths, widths[1:]))


def chunk(random: Random, shape: tuple[int, ...], scale: float) -> memoryview[float]:
    count = 1
    for size in shape:
        count *= size
    values = array("f", (random.uniform(-scale, scale) for _ in range(count)))
    return memoryview(values.tobytes()).cast("f", shape)


class Library:
    """The library on one device: one network, or a population when `networks` is given."""

    def __init__(self, checkpoints: list[Checkpoint], device: Device, inputs: memoryview[float],
                 targets: memoryview[float], options: dict[str, Any], population: bool) -> None:
        self.population = population
        self.options = dict(options) if population else dict(options, vectorized=device == "cpu")
        self.model = (GLEPopulation.from_state_dicts(checkpoints, device=device) if population
                      else MultilayerGLE.from_state_dict(checkpoints[0], device=device))
        # Each side keeps its data on its device, as PyTorch's tensors are.
        self.inputs, self.targets = self.model.to_device(inputs, targets) if population else (inputs.cast("B").cast(
            "f", inputs.shape[1:]), targets.cast("B").cast("f", targets.shape[1:]))

    def chunk(self) -> tuple[float, float | None]:
        started = perf_counter()
        self.model.train(self.inputs, self.targets, **self.options)
        wall = perf_counter() - started
        metrics = self.model.device_metrics
        return wall, None if metrics is None else metrics["seconds"]

    def checkpoints(self) -> list[Checkpoint]:
        return self.model.state_dicts() if self.population else [self.model.state_dict()]


class PyTorch:
    """The PyTorch statement of the same step: eager or compiled in `mode`, and on CUDA one graph per chunk if `graphed`."""

    def __init__(self, checkpoints: list[Checkpoint], device: Device, inputs: memoryview[float],
                 targets: memoryview[float], options: dict[str, Any], mode: str | None, graphed: bool = False) -> None:
        self.device, self.mode = torch.device(device), mode
        self.model = TorchGLE(checkpoints, device=device)
        self.settings = Settings(**options)
        self.inputs, self.targets = (torch.tensor(values.tolist(), dtype=torch.float32, device=self.device)
                                     for values in (inputs, targets))
        self.replay = (self.model.graphed(self.inputs, self.targets, self.settings, compile_mode=mode)
                       if graphed else None)

    def chunk(self) -> tuple[float, float | None]:
        on_gpu = self.device.type == "cuda"
        if on_gpu:
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        started = perf_counter()
        if self.replay is None:
            self.model.train(self.inputs, self.targets, self.settings, compile_mode=self.mode)
        else:
            self.replay()
        if on_gpu:
            end.record()
            torch.cuda.synchronize()
        wall = perf_counter() - started
        return wall, start.elapsed_time(end) / 1000 if on_gpu else None


def implementations(device: Device) -> list[tuple[str, str | None, bool]]:
    """Each implementation's name, its PyTorch compile mode, and whether a CUDA graph runs each chunk."""
    modes: list[tuple[str, str | None, bool]] = [("torch eager", None, False), ("torch compile", "default", False)]
    if device == "cuda":
        modes += [("torch eager cuda graph", None, True), ("torch compile cuda graph", "default", True)]
    return [("library", "library", False)] + modes


def largest_difference(library: Library, pytorch: PyTorch) -> tuple[float, float]:
    """The largest weight or bias difference between the two, absolute and relative to the largest weight."""
    absolute, largest = 0.0, 0.0
    for index, checkpoint in enumerate(library.checkpoints()):
        for layer, (weights, bias) in zip(checkpoint["layers"], pytorch.model.weights(index)):
            for mine, theirs in ((layer["weights"], weights), (layer["bias"], bias)):
                absolute = max([absolute, *(abs(x - y) for x, y in zip(mine, theirs))])
                largest = max([largest, *(abs(x) for x in mine)])
    return absolute, absolute / largest if largest else 0.0


def measure(device: Device, label: str, networks: int | None, batch: int, widths: Sequence[int], steps: int,
            optimizer: str, rounds: int) -> None:
    random = Random(177)
    checkpoints = [network(random, batch, widths).state_dict() for _ in range(networks or 1)]
    shape = (networks or 1, steps, batch)
    inputs, targets = chunk(random, (*shape, widths[0]), 1.), chunk(random, (*shape, widths[-1]), .1)
    options: dict[str, Any] = dict(DYNAMICS, **OPTIMIZERS[optimizer])
    contenders = {}
    torch._dynamo.reset()
    for name, mode, graphed in implementations(device):
        try:
            contenders[name] = (Library(checkpoints, device, inputs, targets, options, networks is not None)
                                if mode == "library" else
                                PyTorch(checkpoints, device, inputs, targets, options, mode, graphed))
            contenders[name].chunk()
        except Exception as error:  # a mode PyTorch cannot run here is reported, not fatal
            print(f"  {name} unavailable: {type(error).__name__}: {str(error).splitlines()[0][:120]}")
            contenders.pop(name, None)
    timings = {name: [] for name in contenders}
    loads = []
    for _ in range(rounds):
        loads.append(os.getloadavg()[0])
        for name, contender in contenders.items():
            timings[name].append(contender.chunk())
    walls = {name: median(wall for wall, _ in samples) for name, samples in timings.items()}
    print(f"{device} {label} networks={networks or 1} {batch=} {widths=} {steps=} {optimizer} "
          f"load {median(loads):.1f}")
    for name, samples in timings.items():
        gpu = [seconds for _, seconds in samples if seconds is not None]
        gpu_text = f", GPU {median(gpu) / steps * 1e6:9.1f} µs" if gpu else ""
        print(f"  {name:26s} wall {walls[name] / steps * 1e6:9.1f} µs per step{gpu_text}, "
              f"{walls[name] / walls['library']:6.2f}x the library")
    for name, contender in contenders.items():
        if name != "library":
            absolute, relative = largest_difference(contenders["library"], contender)
            print(f"  {name} weights after {rounds + 1} chunks differ by at most {absolute:.2e}, "
                  f"{relative:.2e} of the largest")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="+", choices=("cpu", "cuda"))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--cases", nargs="+", default=("dense", "optimizers", "sweep", "population"),
                        choices=("dense", "optimizers", "sweep", "population"))
    args = parser.parse_args()
    torch.set_num_threads(min(len(os.sched_getaffinity(0)), 16))
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.recompile_limit = 64
    print(platform.platform(), platform.python_version(), "torch", torch.__version__,
          "threads", torch.get_num_threads())
    for device in args.devices:
        for case in args.cases:
            if case == "dense":
                for batch, widths, steps in DENSE:
                    measure(device, case, None, batch, widths, steps, "plain", args.rounds)
            if case == "optimizers":
                for optimizer in ("momentum", "adam"):
                    measure(device, case, None, *DENSE[1], optimizer, args.rounds)
                    measure(device, case, 64, *POPULATIONS[0], optimizer, args.rounds)
            if case == "sweep":
                for batch, widths, steps in SWEEP:
                    measure(device, case, None, batch, widths, steps, "plain", args.rounds)
            if case == "population":
                for batch, widths, steps in POPULATIONS:
                    for networks in NETWORK_COUNTS:
                        measure(device, case, networks, batch, widths, steps, "plain", args.rounds)


if __name__ == "__main__":
    main()

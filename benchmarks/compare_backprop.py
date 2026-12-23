"""Time a whole-sequence block update against backpropagation through time in PyTorch, on one GPU.

Run with python -m benchmarks.compare_backprop --device cuda after building
the library for that device, in an environment that has PyTorch; --device
rocm and --device metal time the library against PyTorch on the same GPU,
which PyTorch calls cuda under ROCm and mps under Metal. Every case
builds one network of the MNIST-1D setup in docs/block_learning.md: one
input, `depth` hidden tanh layers of `width` neurons whose membrane time
constants are a third each one step, 0.6 and 1.2, and ten softmax outputs,
over sequences of `steps` steps.

The cases compared, each one weight update on a batch of sequences:

- library Adam: train_blocks over the whole sequence with Adam;
- library Gauss-Newton: the same with optimizer="gauss_newton", a probe every
  fourth update unless --probe-every says otherwise and an inversion after
  every probe unless --invert-every says otherwise, so a group of the updates
  from one inversion to the next is timed and divided by their count, and
  each Kronecker factor kept whole unless --curvature-block names the rows of
  its diagonal blocks;
- library empirical Fisher: the same step with optimizer="empirical_fisher",
  whose factors fold the update's own gradient where Gauss-Newton's fold a
  probe's, so its folding updates run no probe;
- library half and plain half: each of the two with matrix_precision="half",
  and with "plain_half", whose forward products read each layer's inputs
  rounded to half precision alone, as PyTorch's autocast does;
- PyTorch: backprop_reference.ProspectiveNetwork's summed cross-entropy,
  its gradient by autograd and a fused Adam step, eager, compiled by
  torch.compile, and compiled with half-precision products (autocast and a
  gradient scaler). On the mps device, where torch.compile is not used and
  PyTorch's gradient scaler does not run, only the eager step in single
  precision is timed, and PyTorch keeps no peak memory to report.

--precisions narrows the library's cases to the matrix precisions named, and
PyTorch's on CUDA and ROCm to those in single precision where single is
among them and in half precision where a half one is, which keeps the widest
networks' runs short.

Both sides get each batch from host memory, as a training loop would. Each
width first checks that the library's gradient is PyTorch's, on the first
ten sequences of the batch at most and a network of their own that goes
before the timing starts, so that PyTorch's single-precision pass fits at
any batch. Then the library's cases are timed, and then PyTorch's, each
side on a device the other has handed its memory back from, since PyTorch
keeps the memory it freed for its own later use. Within a side, after
warm-up, each round times every case in turn, so a load that comes and goes
on a shared host falls on all of them alike; the median over rounds is
reported.

The memory reported for PyTorch is its peak over its own cases. A library
case reports the device memory its network holds after the case's warm-up,
as `device_metrics` counts it. The library's cases share one network, so
Gauss-Newton's figure adds its curvature to what Adam's took before it,
and the empirical Fisher's, which shares that curvature, is Gauss-Newton's.
Where PyTorch's cases run out of device memory, that is reported instead of
their times.
"""

from __future__ import annotations

import argparse
import gc
from math import sqrt
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from elisa_learn import DenseGLE, MultilayerGLE
from benchmarks.backprop_reference import ProspectiveNetwork

if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Collection

    from elisa_learn._types import Checkpoint, Device, Dynamics, MatrixPrecision

STEP, CLASSES = 0.05, 10
# The most sequences the check of the library's gradient against PyTorch's takes.
AGREEMENT_BATCH = 10
# What a library case's name adds for each matrix precision.
PRECISION_NAMES = {"single": "", "half": " half", "plain_half": " plain half"}
MEMBRANE_TIMES = (STEP, 0.6, 1.2)


def build(width: int, depth: int, batch: int, device: Device, seed: int) -> MultilayerGLE:
    """A MultilayerGLE of the MNIST-1D setup with Glorot-normal weights."""
    rng = np.random.default_rng(seed)
    widths = (1,) + (width,) * depth + (CLASSES,)
    third = width // 3
    hidden_times = [MEMBRANE_TIMES[0]] * third + [MEMBRANE_TIMES[1]] * third + [MEMBRANE_TIMES[2]] * (width - 2 * third)
    layers = []
    for place, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        last = place == depth
        weights = (rng.standard_normal((outputs, inputs)) * sqrt(2.0 / (inputs + outputs))).astype(np.float32)
        layers.append(DenseGLE(batch, inputs, outputs, weights.ravel(), activation="softmax" if last else "tanh",
                               tau_m=[STEP] * outputs if last else hidden_times, tau_r=[STEP] * outputs))
    return MultilayerGLE(layers, device=device)


def batch_of(rng: np.random.Generator, steps: int, batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random input sequences, their labels, and the labels as one-hot targets at every step."""
    inputs = rng.standard_normal((steps, batch, 1)).astype(np.float32)
    labels = rng.integers(0, CLASSES, batch)
    targets = np.ascontiguousarray(np.broadcast_to(np.eye(CLASSES, dtype=np.float32)[labels], (steps, batch, CLASSES)))
    return inputs, labels, targets


TIME: Dynamics = {"dt": STEP, "tau_m": STEP, "tau_r": STEP}


class LibraryAdam:
    group = 1

    def __init__(self, model: MultilayerGLE, steps: int, matrix_precision: MatrixPrecision) -> None:
        self.model, self.steps, self.matrix_precision = model, steps, matrix_precision
        self.name = f"library {self.rule}{PRECISION_NAMES[matrix_precision]}"

    rule = "Adam"

    def held_mebibytes(self) -> float | None:
        """The device memory the network's buffers hold, or None where the backend keeps none on a device."""
        metrics = self.model.device_metrics
        return None if metrics is None else metrics["allocated_bytes"] / 2**20

    def update(self, inputs: np.ndarray, labels: np.ndarray, targets: np.ndarray) -> None:
        self.model.reset_state()
        self.model.train_blocks(inputs, targets, block=self.steps, boundary="zero", optimizer="adam", eta=1e-3,
                                matrix_precision=self.matrix_precision, **TIME)


class LibraryGaussNewton(LibraryAdam):
    rule, optimizer = "Gauss-Newton", "gauss_newton"

    def __init__(self, model: MultilayerGLE, steps: int, matrix_precision: MatrixPrecision,
                 curvature: tuple[int, int, int] = (4, 0, 1)) -> None:
        super().__init__(model, steps, matrix_precision)
        # A probe comes every `probe_every` updates and an inversion after every `invert_every`th probe, so a group of
        # the updates from one inversion to the next is timed together; the factors are kept as diagonal blocks of
        # about `curvature_block` rows, or whole where that is zero.
        self.probe_every, self.curvature_block, self.invert_every = curvature
        self.group = self.probe_every * self.invert_every

    def update(self, inputs: np.ndarray, labels: np.ndarray, targets: np.ndarray) -> None:
        self.model.reset_state()
        self.model.train_blocks(inputs, targets, block=self.steps, boundary="zero", optimizer=self.optimizer, eta=1.0,
                                trust=False, damping=0.01, damping_floor=0.01, step_bound=0.001,
                                probe_every=self.probe_every, curvature_block=self.curvature_block,
                                invert_every=self.invert_every,
                                matrix_precision=self.matrix_precision, **TIME)


class LibraryEmpiricalFisher(LibraryGaussNewton):
    """The Gauss-Newton case's step with the empirical Fisher as its curvature."""
    rule, optimizer = "empirical Fisher", "empirical_fisher"


class TorchDevice:
    """PyTorch's side of the library's device: PyTorch's name for the GPU, and its calls to wait for the GPU and to
    measure and hand back the GPU's memory."""

    def __init__(self, library_device: str) -> None:
        self.name = {"metal": "mps", "rocm": "cuda"}.get(library_device, library_device)
        self.calls = torch.mps if self.name == "mps" else torch.cuda
        # torch.compile, and the gradient scaler that half precision needs, are used only where they run, on CUDA and
        # ROCm. Each variant is whether the step is compiled and whether its products are in half precision.
        self.compiles = self.name == "cuda"
        self.variants = ((False, False), (True, False), (True, True)) if self.compiles else ((False, False),)

    def description(self) -> str:
        return torch.cuda.get_device_name() if self.name == "cuda" else self.name

    def synchronize(self) -> None:
        self.calls.synchronize()

    def release(self) -> None:
        """Hand the device memory that nothing holds any longer back to the device, and restart PyTorch's peak."""
        gc.collect()
        self.calls.empty_cache()
        if self.name == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def peak_mebibytes(self) -> float | None:
        """PyTorch's peak memory since the last release, or None where PyTorch keeps no peak for the device."""
        return torch.cuda.max_memory_allocated() / 2**20 if self.name == "cuda" else None


class TorchAdam:
    """Backpropagation through time and a fused Adam step; compiled and in half precision where asked."""
    group = 1

    def __init__(self, checkpoint: Checkpoint, steps: int, device: TorchDevice, compiled: bool, half: bool) -> None:
        self.name = "PyTorch " + ("compiled" if compiled else "eager") + (" half" if half else "")
        self.device, self.half = device, half
        self.network = ProspectiveNetwork(checkpoint, dt=STEP, steps=steps, device=device.name)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=1e-3, fused=True)
        self.scaler = torch.amp.GradScaler(device.name, enabled=half)
        self.loss = torch.compile(self.network.loss) if compiled else self.network.loss

    def held_mebibytes(self) -> None:
        """None: PyTorch's memory is its peak over all its cases."""
        return None

    def update(self, inputs: np.ndarray, labels: np.ndarray, targets: np.ndarray) -> None:
        frames = torch.from_numpy(inputs).to(self.device.name)
        wanted = torch.from_numpy(labels).to(self.device.name)
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.name, dtype=torch.float16, enabled=self.half):
            loss = self.loss(frames, wanted)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.device.synchronize()


def gradient_agreement(model: MultilayerGLE, checkpoint: Checkpoint, inputs: np.ndarray, labels: np.ndarray,
                       targets: np.ndarray, steps: int, device: Device) -> tuple[float, float]:
    """The cosine between the library's plain-descent step and PyTorch's negative gradient, and their relative
    distance, the library's step scaled back by the batch it averages over."""
    model.reset_state()
    model.train_blocks(inputs, targets, block=steps, boundary="zero", optimizer="sgd", eta=1.0, **TIME)
    after = model.state_dict()["layers"]
    network = ProspectiveNetwork(checkpoint, dt=STEP, steps=steps, device=device)
    network.loss(torch.from_numpy(inputs).to(device), torch.from_numpy(labels).to(device)).backward()
    library, reference = [], []
    for before, moved, weights, bias in zip(checkpoint["layers"], after, network.weights, network.biases):
        library += [np.subtract(moved["weights"], before["weights"]), np.subtract(moved["bias"], before["bias"])]
        reference += [-weights.grad.cpu().numpy().ravel() / inputs.shape[1], -bias.grad.cpu().numpy() / inputs.shape[1]]
    library, reference = np.concatenate(library).astype(np.float64), np.concatenate(reference).astype(np.float64)
    cosine = library @ reference / (np.linalg.norm(library) * np.linalg.norm(reference))
    return cosine, np.linalg.norm(library - reference) / np.linalg.norm(reference)


def timed(cases: list[Any], data: tuple[np.ndarray, np.ndarray, np.ndarray],
          rounds: int) -> tuple[dict[str, float], dict[str, float], dict[str, float | None]]:
    """Each case's median seconds per update, how long its warm-up took, and the device memory it holds after it,
    None where it does not tell."""
    warm_up, memory = {}, {}
    for case in cases:
        started = perf_counter()
        for _ in range(case.group * 2):
            case.update(*data)
        warm_up[case.name] = perf_counter() - started
        memory[case.name] = case.held_mebibytes()
    timings = {case.name: [] for case in cases}
    for _ in range(rounds):
        for case in cases:
            started = perf_counter()
            for _ in range(case.group):
                case.update(*data)
            timings[case.name].append((perf_counter() - started) / case.group)
    return {name: median(values) for name, values in timings.items()}, warm_up, memory


def checked_gradient(arguments: Namespace, torch_device: TorchDevice, width: int, batch: int,
                     data: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[float, float]:
    """The gradient agreement on the first AGREEMENT_BATCH sequences of the batch at most, on a network of their
    own, with the timed network's weights, that goes with its device memory when this returns."""
    sequences = min(batch, AGREEMENT_BATCH)
    inputs, labels, targets = data
    model = build(width, arguments.depth, sequences, arguments.device, arguments.seed)
    return gradient_agreement(model, model.state_dict(), np.ascontiguousarray(inputs[:, :sequences]),
                              labels[:sequences], np.ascontiguousarray(targets[:, :sequences]), arguments.steps,
                              torch_device.name)


def library_side(arguments: Namespace, torch_device: TorchDevice, width: int, batch: int,
                 data: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[Any, ...]:
    """The network's starting weights, the gradient agreement, and the library's timings, warm-ups and device
    memory. The networks and their device memory go when this returns."""
    agreement = checked_gradient(arguments, torch_device, width, batch, data)
    torch_device.release()
    model = build(width, arguments.depth, batch, arguments.device, arguments.seed)
    checkpoint = model.state_dict()
    # The library's cases share one network, whose buffers the widest networks fill the device with once; how long an
    # update takes does not depend on the values of the weights it starts from.
    curvature = (arguments.probe_every, arguments.curvature_block, arguments.invert_every)
    cases = [case for precision in arguments.precisions
             for case in (LibraryAdam(model, arguments.steps, precision),
                          LibraryGaussNewton(model, arguments.steps, precision, curvature),
                          LibraryEmpiricalFisher(model, arguments.steps, precision, curvature))]
    return checkpoint, agreement, *timed(cases, data, arguments.rounds)


def compared(half: bool, precisions: Collection[str]) -> bool:
    """Whether PyTorch's case in half precision, or in single where `half` is false, has a library case to be
    compared with among `precisions`."""
    return any((precision != "single") == half for precision in precisions)


def measure(arguments: Namespace, torch_device: TorchDevice, width: int,
            batch: int) -> tuple[dict[str, float], tuple[float, float], dict[str, float],
                              dict[str, float | None], float | str | None]:
    """Median milliseconds per update of every case at one width and batch, the gradient agreement, each case's
    warm-up, each library case's device memory, and PyTorch's peak memory: None where PyTorch keeps none, and
    "out of memory" where its cases did not fit, which then have no times."""
    # The networks of every width share the code of their loss, and torch.compile stops recompiling one piece of code
    # after a few shapes and falls back to running it uncompiled, so each width starts from no compiled code.
    torch._dynamo.reset()
    data = batch_of(np.random.default_rng(arguments.seed), arguments.steps, batch)
    checkpoint, agreement, timings, warm_up, held = library_side(arguments, torch_device, width, batch, data)
    torch_device.release()
    try:
        cases = [TorchAdam(checkpoint, arguments.steps, torch_device, compiled, half)
                 for compiled, half in torch_device.variants
                 if compiled or arguments.eager or not torch_device.compiles
                 if not torch_device.compiles or compared(half, arguments.precisions)]
        torch_timings, torch_warm_up, _ = timed(cases, data, arguments.rounds)
        memory = torch_device.peak_mebibytes()
    except torch.OutOfMemoryError:
        torch_timings, torch_warm_up, memory = {}, {}, "out of memory"
    timings = {name: seconds * 1000 for name, seconds in {**timings, **torch_timings}.items()}
    return timings, agreement, {**warm_up, **torch_warm_up}, held, memory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--widths", type=int, nargs="+", default=[53, 128, 256, 512, 1024])
    parser.add_argument("--batches", type=int, nargs="+", default=[10])
    parser.add_argument("--depth", type=int, default=6, help="hidden layers")
    parser.add_argument("--steps", type=int, default=1440, help="steps per sequence")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--probe-every", type=int, default=4,
                        help="Gauss-Newton's updates from one probe and inversion of the curvature to the next")
    parser.add_argument("--curvature-block", type=int, default=0,
                        help="the rows of each diagonal block Gauss-Newton keeps of a factor, or 0 for whole factors")
    parser.add_argument("--invert-every", type=int, default=1,
                        help="Gauss-Newton's probes from one inversion of the curvature to the next")
    parser.add_argument("--precisions", nargs="+", default=list(PRECISION_NAMES), choices=list(PRECISION_NAMES),
                        help="the library's matrix precisions to time, and PyTorch's to match")
    parser.add_argument("--eager", action="store_true", help="also time PyTorch without torch.compile")
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    torch_device = TorchDevice(arguments.device)
    print(f"{torch_device.description()}, PyTorch {torch.__version__}, depth {arguments.depth}, "
          f"{arguments.steps} steps, {arguments.rounds} rounds", flush=True)
    for batch in arguments.batches:
        for width in arguments.widths:
            timings, (cosine, distance), warm_up, held, memory = measure(arguments, torch_device, width, batch)
            peak = {None: "not kept", "out of memory": "out of memory"}.get(memory) or f"{memory:.0f} MiB"
            print(f"width {width:5d} batch {batch:4d}  gradient cosine {cosine:.7f} distance {distance:.1e}  "
                  f"PyTorch peak memory {peak}", flush=True)
            fastest = min((value for name, value in timings.items() if name.startswith("PyTorch")), default=None)
            for name, value in timings.items():
                ratio = "" if fastest is None else f"  {value / fastest:5.2f} x fastest PyTorch"
                holds = "" if held.get(name) is None else f", holds {held[name]:.0f} MiB"
                print(f"    {name:24s} {value:9.2f} ms{ratio}  (warm-up {warm_up[name]:.1f} s{holds})", flush=True)


if __name__ == "__main__":
    main()

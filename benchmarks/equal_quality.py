"""How long the processor and a GPU take to the same result, on made-up data.

    python3 -m benchmarks.equal_quality ridge
    python3 -m benchmarks.equal_quality blocks cuda

`ridge` fits one ridge model in FP64 four times: row by row on one core, which is the reference, row by row in shares
that `--threads` threads learn and then merge, in one panel on the processor, and in one panel on an NVIDIA card. Each
line gives the largest absolute error of the weights against the reference, and the program fails where it exceeds
1e-9. Build `make library`, `make ridge-qr` and `make ridge-cuda` first. The panel on the processor takes as many
threads as its LAPACK does; OpenBLAS reads `OPENBLAS_NUM_THREADS`.

`blocks` trains one network in blocks, in FP32, on the processor and on the GPU named. The loss that the processor
reaches in the last pass is the quality to reach. A pass is as good when its loss exceeds that by at most one part in
100,000, since the devices round differently. Each line gives the time and the passes until then, and the largest
absolute difference of the final weights from the processor's.

`cpu_seconds` is the processor time of all threads, so that divided by `seconds` it says how many cores were busy.
`device_bytes` is the most memory of the device that the fit's buffers took together. The driver's own memory is not
in it. Every fit is repeated, the devices take turns, and each run prints one line of JSON.
"""

from __future__ import annotations

import argparse
from array import array
import importlib
import json
from random import Random
from threading import Thread
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Any

from elisa_learn import MultilayerGLE, _cpu
from elisa_learn.estimation import RidgeLearner
from elisa_learn.networks import BlockLearner, DenseNetwork

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from elisa_learn._types import Dynamics

    Ridge = Callable[[array[float], array[float], array[float], array[float]], tuple[array[float], int]]

GATE = 1e-9
PENALTY = 1.0
ROUNDING = 1e-5
TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}
BLOCK = 32


def zeros(count: int) -> array[float]:
    return array("d", bytes(8 * count))


def largest_difference(one: array[float], other: array[float]) -> float:
    return max(abs(x - y) for x, y in zip(one, other, strict=True))


def at_once(threads: Iterable[Thread]) -> None:
    started = list(threads)
    for thread in started:
        thread.start()
    for thread in started:
        thread.join()


def ridge_fits(width: int, outputs: int, rows: int, threads: int) -> dict[str, Ridge]:
    """Each way to fit: from the prior's factor and targets, the features and the responses to weights and bytes."""
    columns = width + outputs

    def serial(upper: array[float], targets: array[float], features: array[float],
               responses: array[float]) -> tuple[array[float], int]:
        weights = zeros(width * outputs)
        _cpu.ridge_update(upper, targets, width, features, responses)
        _cpu.ridge_coefficients(upper, targets, width, weights)
        return weights, 0

    def shares(upper: array[float], targets: array[float], features: array[float],
               responses: array[float]) -> tuple[array[float], int]:
        learners = [RidgeLearner(width, outputs, penalty=PENALTY) for _ in range(threads)]
        ends = [rows * number // threads for number in range(threads + 1)]
        every, answers = memoryview(features), memoryview(responses)
        for learner in learners:
            learner.share(threads)
        at_once(Thread(target=learner.observe, args=(every[first * width:last * width],
                                                     answers[first * outputs:last * outputs]))
                for learner, first, last in zip(learners, ends, ends[1:]))
        while len(learners) > 1:
            at_once(Thread(target=one.merge, args=(other,)) for one, other in zip(learners[::2], learners[1::2]))
            learners = learners[::2]
        learners[0].solve()
        return learners[0].coefficients(), 0

    def panel(upper: array[float], targets: array[float], features: array[float],
              responses: array[float]) -> tuple[array[float], int]:
        weights, panels = zeros(width * outputs), importlib.import_module("elisa_learn.ridge_qr")
        panels.update(upper, targets, width, features, responses, zeros((width + rows) * columns), zeros(columns),
                      zeros(64 * columns))
        panels.coefficients(upper, targets, width, weights)
        return weights, 0

    def card(upper: array[float], targets: array[float], features: array[float],
             responses: array[float]) -> tuple[array[float], int]:
        weights, metrics = zeros(width * outputs), zeros(3)
        importlib.import_module("elisa_learn.ridge_cuda").update(
            upper, targets, width, features, responses, zeros((width + rows) * columns), 0, zeros(width * outputs),
            weights, metrics)
        return weights, int(metrics[2])

    return {"cpu, one row at a time": serial, f"cpu, {threads} shares": shares, "cpu, one panel": panel,
            "cuda, one panel": card}


def ridge(width: int, outputs: int, rows: int, threads: int, repeats: int) -> bool:
    random = Random(0)
    features = array("d", (random.gauss(0, 1) for _ in range(width * rows)))
    responses = array("d", (random.gauss(0, 1) for _ in range(outputs * rows)))
    reference: array[float] | None = None
    passed = True
    for repeat in range(repeats):
        for name, fit in ridge_fits(width, outputs, rows, threads).items():
            upper = array("d", (PENALTY ** 0.5 if row == column else 0.0
                                for row in range(width) for column in range(row, width)))
            # The fit row by row works in the arrays it is given.
            given = (upper, zeros(width * outputs), features[:], responses[:])
            begun, busy = perf_counter(), process_time()
            weights, taken = fit(*given)
            seconds, busy = perf_counter() - begun, process_time() - busy
            reference = reference or weights
            error = largest_difference(weights, reference)
            passed = passed and error <= GATE
            print(json.dumps({"fit": "ridge", "on": name, "repeat": repeat, "seconds": round(seconds, 4),
                              "cpu_seconds": round(busy, 4), "largest_error": error, "device_bytes": taken}),
                  flush=True)
    return passed


def device_bytes(device: str, batch: int, widths: tuple[int, ...], inputs: memoryview, targets: memoryview) -> int:
    model = MultilayerGLE.from_widths(batch, widths, activation="tanh", seed=1, device=device)
    model.train_blocks(inputs, targets, block=BLOCK, eta=0.01, boundary="zero", **TIMING)
    return model.device_metrics["allocated_bytes"]


def blocks(device: str, batch: int, widths: tuple[int, ...], steps: int, passes: int, repeats: int) -> None:
    random = Random(0)

    def frames(width: int, scale: float) -> memoryview:
        values = array("f", (random.uniform(-scale, scale) for _ in range(steps * batch * width)))
        return memoryview(values).cast("B").cast("f", (steps, batch, width))

    inputs, targets = frames(widths[0], 1.0), frames(widths[-1], 0.5)
    taken = {"cpu": 0, device: device_bytes(device, batch, widths, inputs, targets)}
    quality: float | None = None
    reference: array[float] | None = None
    for repeat in range(repeats):
        for place in ("cpu", device):
            network = DenseNetwork(batch, widths, ("tanh",) * (len(widths) - 1), seed=1, optimizer="adam")
            learner: Any = BlockLearner(network, block=BLOCK, boundary="zero", device=place)
            begun, busy = perf_counter(), process_time()
            losses = learner.train(inputs, targets, rates=[0.001] * passes, momentum=0.9, second_decay=0.999,
                                   **TIMING).losses
            seconds, busy = perf_counter() - begun, process_time() - busy
            weights = array("d", (value for layer in range(len(widths) - 1)
                                  for value in network.part(layer, "weights")))
            quality = losses[-1] if quality is None else quality
            reference = reference or weights
            needed = next((number for number, loss in enumerate(losses, 1) if loss <= quality * (1 + ROUNDING)), None)
            print(json.dumps({"fit": "blocks", "on": place, "repeat": repeat, "seconds": round(seconds, 4),
                              "cpu_seconds": round(busy, 4), "passes_to_quality": needed,
                              "seconds_to_quality": None if needed is None else round(seconds * needed / passes, 4),
                              "first_loss": losses[0], "last_loss": losses[-1],
                              "largest_difference": largest_difference(weights, reference),
                              "device_bytes": taken[place]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fit", choices=("ridge", "blocks"))
    parser.add_argument("device", nargs="?", default="cuda", choices=("metal", "cuda", "rocm"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--width", type=int, default=512, help="the ridge fit's features, or a layer's neurons")
    parser.add_argument("--outputs", type=int, default=8)
    parser.add_argument("--rows", type=int, default=16384, help="the rows of the ridge fit")
    parser.add_argument("--threads", type=int, default=4, help="the threads that learn a ridge fit in shares")
    parser.add_argument("--batch", type=int, default=64, help="the batch of the network")
    parser.add_argument("--steps", type=int, default=256, help="the steps of the network's lessons")
    parser.add_argument("--passes", type=int, default=20, help="how often the network sees its lessons")
    chosen = parser.parse_args()
    if chosen.fit == "blocks":
        widths = (chosen.width // 4, chosen.width, chosen.width, chosen.outputs)
        blocks(chosen.device, chosen.batch, widths, chosen.steps, chosen.passes, chosen.repeats)
    elif not ridge(chosen.width, chosen.outputs, chosen.rows, chosen.threads, chosen.repeats):
        raise SystemExit(f"an error of the weights exceeds {GATE}")


if __name__ == "__main__":
    main()

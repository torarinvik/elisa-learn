"""Median microseconds per external step. Run with python -m benchmarks.two_layer."""

from __future__ import annotations

from statistics import median
from timeit import repeat
from typing import TYPE_CHECKING

from elisa_learn import TwoLayerGLE, _cpu
from elisa_learn._arguments import _matrix
from elisa_learn._layers import _record

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Floats


def measure(batch: int, width: int, hidden: int, outputs: int, calls: int, eta: float) -> None:
    network = TwoLayerGLE(batch, width, hidden, outputs,
                          [.01] * (width * hidden), [.01] * (hidden * outputs))
    inputs, signals = [[.1] * width for _ in range(batch)], [[.2] * outputs for _ in range(batch)]

    def convert() -> tuple[Floats, Floats]:
        return _matrix(inputs, batch, width, "inputs"), _matrix(signals, batch, outputs, "signals")

    x, e = convert()
    first, second = (_record(layer, layer._state_buffers()) for layer in (network.hidden, network.output))

    def native(steps: int) -> None:
        _cpu.advance_pair(first, second, x, e, batch, width, hidden, outputs, steps, .25, 2., 1., eta)

    def public(steps: int = 1) -> None:
        network.advance(inputs, signals, steps=steps, dt=.25, tau_m=2., tau_r=1., eta=eta)

    def timing(function: Callable[[], object]) -> float:
        return 1e6 * median(repeat(function, number=calls, repeat=7)) / calls

    overhead = timing(lambda: native(0))
    elapsed = timing(lambda: native(1))
    print(f"{batch=} {width=} {hidden=} {outputs=} {eta=}  public {timing(public):.2f} us, "
          f"32-step call per step {timing(lambda: public(32)) / 32:.2f} us, "
          f"batch conversion {timing(convert):.2f} us, paired binding call {overhead:.2f} us, "
          f"estimated kernel work {elapsed - overhead:.2f} us")


if __name__ == "__main__":
    for eta in (0., 1e-5):
        measure(2, 2, 3, 1, 300, eta)
        measure(32, 64, 96, 16, 20, eta)

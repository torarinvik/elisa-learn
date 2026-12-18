"""Median microseconds per external step. Run with python -m benchmarks.two_layer."""
from statistics import median
from timeit import repeat

from elisa_learn import TwoLayerGLE, _cpu, _matrix


def measure(batch, width, hidden, outputs, calls, eta):
    network = TwoLayerGLE(batch, width, hidden, outputs,
                          [.01] * (width * hidden), [.01] * (hidden * outputs))
    inputs, signals = [[.1] * width for _ in range(batch)], [[.2] * outputs for _ in range(batch)]
    def convert():
        return _matrix(inputs, batch, width, "inputs"), _matrix(signals, batch, outputs, "signals")

    x, e = convert()
    def native(steps):
        _cpu.advance_pair(network.hidden, network.output, x, e, batch, width, hidden,
                          outputs, steps, .25, 2., 1., eta)

    def public(steps=1):
        network.advance(inputs, signals, steps=steps, dt=.25, tau_m=2., tau_r=1., eta=eta)

    def timing(function):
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

"""Time a population of small networks against the number of networks trained together."""
import argparse
from array import array
import platform
from random import Random
from statistics import median
from time import perf_counter

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE


def network(random, batch, widths):
    return MultilayerGLE(DenseGLE(batch, width, outputs,
                                  [random.uniform(-.05, .05) for _ in range(width * outputs)])
                         for width, outputs in zip(widths, widths[1:]))


def measure(device, networks, batch, widths, steps):
    random = Random(177)

    def chunks(width, scale):
        data = array("f", (random.uniform(-scale, scale)
                           for _ in range(networks * steps * batch * width)))
        return memoryview(data.tobytes()).cast("f", (networks, steps, batch, width))

    population = GLEPopulation((network(random, batch, widths) for _ in range(networks)),
                               device=device)
    inputs, targets = chunks(widths[0], 1.), chunks(widths[-1], .1)
    options = dict(dt=.25, tau_m=2., tau_r=1., eta=1e-4)
    population.train(inputs, targets, **options)
    timings, execution = [], []
    for _ in range(7):
        started = perf_counter()
        population.train(inputs, targets, **options)
        timings.append(perf_counter() - started)
        if population.device_metrics is not None:
            execution.append(population.device_metrics["seconds"])
    step = median(timings) / steps
    on_device = f", {median(execution) / steps / networks * 1e6:8.2f} of them on the GPU" if execution else ""
    print(f"{device=} {networks=:5d} {batch=} {widths=}: {step * 1e6:9.1f} µs per step, "
          f"{step / networks * 1e6:8.2f} µs per network step{on_device}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="+", choices=("cpu", "metal", "cuda", "rocm"))
    parser.add_argument("--networks", type=int, nargs="+", default=(1, 4, 16, 64, 256))
    args = parser.parse_args()
    print(platform.platform(), platform.python_version())
    for batch, widths, steps in ((16, (8, 16, 4), 64), (100, (1, 8, 8, 8, 8, 8, 8, 10), 32)):
        for device in args.devices:
            for networks in args.networks:
                measure(device, networks, batch, widths, steps)


if __name__ == "__main__":
    main()

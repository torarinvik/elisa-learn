"""Measure a fixed sparse training workload as the number of available experts grows."""

from array import array
from hashlib import sha256
from random import Random
from statistics import median
from time import perf_counter_ns, process_time_ns

from elisa_latent_equilibrium import MultilayerGLE, _cpu
from elisa_latent_equilibrium.experts import ExpertNetwork


def noise(length, seed):
    random = Random(seed)
    return array("f", (random.gauss(0, 1) for _ in range(length)))


def measure(count):
    experts = [MultilayerGLE.from_widths(4, (3, 4, 2), seed=5 + i) for i in range(count)]
    router = MultilayerGLE.from_widths(4, (3, 5, count), seed=55)
    team = ExpertNetwork(experts, router, keep=2)
    inputs, signals = noise(32 * 3, 1), noise(32 * 2, 5)
    digest = sha256()
    cpu, wall = [], []
    for step in range(28):
        start = perf_counter_ns()
        before = process_time_ns()
        answers = team.rows(inputs)
        backward = team.backward(signals, input_signals=True)
        team.step(0.001)
        elapsed = process_time_ns() - before
        duration = perf_counter_ns() - start
        if step >= 4:
            cpu.append(elapsed)
            wall.append(duration)
        for buffer in (answers, backward, team._choice["chosen"], team._choice["shares"]):
            digest.update(buffer)
    print(f"{count:4} {median(cpu) / 1000:10.1f} {median(wall) / 1000:10.1f} "
          f"{32e9 * len(wall) / sum(wall):10.1f} {digest.hexdigest()}")


if __name__ == "__main__":
    print(_cpu.__file__)
    print("size     cpu_us    wall_us     rows/s sha256")
    for size in (3, 32, 128, 512):
        measure(size)

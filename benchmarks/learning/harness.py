"""Running the arms of a benchmark over several seeds, and telling how they did."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from math import tanh
from random import Random
from statistics import mean
from time import perf_counter
from typing import TYPE_CHECKING, Any, NamedTuple

from elisa_learn import MultilayerGLE, RowTrainer
from elisa_learn._layers import _host_parts

if TYPE_CHECKING:
    from array import array
    from collections.abc import Iterator, Sequence

    from elisa_learn._types import Gates

    # Learns a benchmark's task from a seed and tells a meter how it did.
    Arm = Callable[["Meter", int], None]


class Benchmark(NamedTuple):
    """A task and the ways of learning it to compare: `arms` maps names to functions of a Meter and a seed.

    A score of `target` is good enough; one is the best there is.
    """

    title: str
    target: float
    arms: Mapping[str, Arm]


class Meter:
    """What one run of an arm measures.

    Arms learn within learning(), and report how well they do on cases they
    never learned from with score().
    """

    def __init__(self, target: float) -> None:
        self._target = target
        self.final, self.reached, self.seconds, self.response, self.memory = 0.0, None, 0.0, 0.0, 0

    @contextmanager
    def learning(self) -> Iterator[None]:
        started = perf_counter()
        yield
        self.seconds += perf_counter() - started

    def score(self, value: float, interactions: int) -> float:
        """How well it does now, after so many examples or steps of a world."""
        self.final = value
        if self.reached is None and value >= self._target:
            self.reached = interactions
        return value

    def answer(self, function: Callable[[], object], repeats: int = 50) -> None:
        """Time one answer, such as a batch of predictions or a choice, without its first time."""
        function()
        started = perf_counter()
        for _ in range(repeats):
            function()
        self.response = (perf_counter() - started) / repeats

    def holds(self, *networks: object) -> None:
        """Count the memory of networks, with all they keep for learning."""
        self.memory = sum(len(buffer) * buffer.itemsize for network in networks for layer in network.layers
                          for buffer in _host_parts(layer, layer._state_buffers()) if buffer is not None)


def run(benchmark: Benchmark, seeds: int) -> list[dict[str, float | str | None]]:
    """Run every arm on as many seeds, and return a row of averages for each."""
    rows = []
    for name, arm in benchmark.arms.items():
        meters = []
        for seed in range(1, seeds + 1):
            meter = Meter(benchmark.target)
            arm(meter, seed)
            meters.append(meter)
        reached = [meter.reached for meter in meters if meter.reached is not None]
        rows.append(dict(arm=name, score=mean(meter.final for meter in meters),
                         worst=min(meter.final for meter in meters), reached=f"{len(reached)} of {seeds}",
                         interactions=round(mean(reached)) if reached else None,
                         seconds=mean(meter.seconds for meter in meters),
                         microseconds=1e6 * mean(meter.response for meter in meters),
                         kilobytes=mean(meter.memory for meter in meters) / 1024))
    return rows


def network(widths: tuple[int, ...], *, batch: int = 32, seed: int = 1, **options: Any) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths, seed=seed, **options)


def learner(widths: tuple[int, ...], *, batch: int = 32, seed: int = 1, **options: Any) -> RowTrainer:
    """A network that answers each row on its own, and its trainer."""
    settings: dict[str, Any] = {"optimizer": "adam", **options}
    return RowTrainer(network(widths, batch=batch, seed=seed), **settings)


def lesson(trainer: RowTrainer, inputs: array[float], targets: array[float], eta: float, *,
           gates: Gates | None = None) -> float:
    """Teach rows of targets, flat, and return the mean squared error before."""
    signals = trainer.rows(inputs, gates=gates)[:]
    for place, target in enumerate(targets):
        signals[place] = target - signals[place]
    trainer.backward(signals)
    trainer.step(eta)
    return sum(signal * signal for signal in signals) / len(signals)


def explained(answers: Sequence[float], targets: Sequence[float]) -> float:
    """The share of the targets' variance that the answers explain: one is perfect, zero no better than their mean."""
    targets = list(targets)
    middle = mean(targets)
    missed = sum((target - answer) ** 2 for answer, target in zip(answers, targets))
    return 1.0 - missed / (sum((target - middle) ** 2 for target in targets) or 1.0)


def random_function(inputs: int, seed: int, hidden: int = 6) -> Callable[[Sequence[float]], float]:
    """A smooth function of rows of numbers, drawn at random."""
    generator = Random(seed)
    parts = [([generator.gauss(0, 1.5) for _ in range(inputs)], generator.gauss(0, 1), generator.gauss(0, 1))
             for _ in range(hidden)]

    def value(row: Sequence[float]) -> float:
        return sum(scale * tanh(shift + sum(weight * own for weight, own in zip(weights, row)))
                   for weights, shift, scale in parts)
    return value

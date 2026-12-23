"""Train teams of more and more experts, of which each row uses two: the time of a step and what of it is Python's."""

from __future__ import annotations

import gc
from argparse import ArgumentParser
from array import array
from hashlib import sha256
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

from benchmarks import _cpu_budget, _library_budget
from elisa_learn import MultilayerGLE
from elisa_learn.experts import (
    ExpertNetwork,
    PackedTrainingRoutes,
    RouteFlags,
    TrainingRoute,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchmarks._cpu_budget import Budget
    from elisa_learn._types import Floats

SIZES: Final = 3, 32, 128, 512
ROWS: Final = 32
INPUTS: Final = 3
OUTPUTS: Final = 2
# The optimizer steps of a short schedule, and how many such schedules a measured window has.
STEPS: Final = 28
SCHEDULES: Final = 64
WINDOWS: Final = 5


def noise(length: int, seed: int) -> array[float]:
    random = Random(seed)
    return array("f", (random.gauss(0, 1) for _ in range(length)))


class Workload:
    """A team that takes the same optimizer steps over the same rows, many in a call or one by one."""

    def __init__(self, count: int, optimizer: Literal["sgd", "adam"], momentum: float, accumulate: bool) -> None:
        experts = [MultilayerGLE.from_widths(4, (INPUTS, 4, OUTPUTS), seed=5 + place) for place in range(count)]
        router = MultilayerGLE.from_widths(4, (INPUTS, 5, count), seed=55)
        self.team = ExpertNetwork(experts, router, keep=2, optimizer=optimizer, momentum=momentum)
        self.accumulate = accumulate
        self.inputs, self.signals = noise(ROWS * INPUTS, 1), noise(ROWS * OUTPUTS, 5)
        self.taken: list[Floats] = []

    def packed(self, steps: int = STEPS) -> None:
        """A schedule in a catalogue of batches."""
        flags = ([RouteFlags.INPUT_SIGNALS, RouteFlags.EXPLORE | RouteFlags.UPDATE] if self.accumulate
                 else [RouteFlags.INPUT_SIGNALS | RouteFlags.UPDATE])
        routes = PackedTrainingRoutes(self.inputs, self.signals, [0] * (steps * len(flags)), batch_size=ROWS, flags=flags * steps)
        answers = self.team.train_routes(routes, eta=0.001).answers
        self.taken = [answers[-STEPS * len(flags) * ROWS * OUTPUTS:]]

    def whole(self) -> None:
        """All schedules of a window in one."""
        self.packed(SCHEDULES * STEPS)

    def listed(self) -> None:
        """A schedule as a list of routes, which Python packs."""
        routes = [TrainingRoute(self.inputs, self.signals, input_signals=True, update=not self.accumulate)]
        if self.accumulate:
            routes.append(TrainingRoute(self.inputs, self.signals, explore=True))
        self.taken = [answers for answers, _ in self.team.train_routes(routes * STEPS, eta=0.001)]

    def single(self) -> None:
        """A schedule with a call for each part of a step."""
        self.taken = []
        for _ in range(STEPS):
            self.taken.append(array("f", self.team.rows(self.inputs)))
            self.team.backward(self.signals, input_signals=True)
            if self.accumulate:
                self.taken.append(array("f", self.team.rows(self.inputs, explore=True)))
                self.team.backward(self.signals)
            self.team.step(0.001)

    def digest(self) -> str:
        """What the last schedule answered and what all of them made of the weights."""
        found = sha256()
        for answers in self.taken:
            found.update(answers)
        for trainer in (*self.team.experts, self.team.router):
            for layer in trainer.network.layers:  # type: ignore[union-attr]  # no expert here is a mixture
                for values in (layer.weights, layer.bias, layer.velocity, layer.second_moment):
                    found.update(values)
        return found.hexdigest()


class Form(NamedTuple):
    """A way to train through a window, and how often it enters which functions of the library."""

    train: Callable[[Workload], None]
    entry: str
    # What the form is of a whole window in one call, or None for that one.
    kind: str | None
    crossings: Callable[[int], dict[str, int]]


FORMS: Final[dict[str, Form]] = {
    "whole": Form(Workload.whole, "mixtures_follow", None, lambda _: {"mixtures_follow": 1}),
    "packed": Form(Workload.packed, "mixtures_follow", "single step", lambda _: {"mixtures_follow": 1}),
    "listed": Form(Workload.listed, "mixtures_follow", "conversion", lambda _: {"mixtures_follow": 1}),
    "single": Form(Workload.single, "mixtures_step", "single step", lambda routes: {
        "mixtures_answer": routes * STEPS, "mixtures_credit": routes * STEPS, "mixtures_step": STEPS}),
}


def measure(count: int, name: str, optimizer: Literal["sgd", "adam"], momentum: float, accumulate: bool,
            budget: Budget | None = None) -> str:
    """The digest of windows of training, whose times are printed or, with a budget, gated."""
    work, form = Workload(count, optimizer, momentum, accumulate), FORMS[name]
    calls = SCHEDULES if form.kind else 1

    def window() -> None:
        for _ in range(calls):
            form.train(work)

    # The first window makes room for the rows, and what that leaves behind is not collected inside a later one.
    window()
    gc.collect()
    if budget:
        expected = {entry: calls * number for entry, number in form.crossings(1 + accumulate).items()}
        budget.check(f"{name}, {count} experts", form.entry, window, WINDOWS, expected_calls=expected,
                     form=None if form.kind is None else (form.kind, f"whole, {count} experts"))
    else:
        durations = []
        for _ in range(WINDOWS):
            started = perf_counter_ns()
            window()
            durations.append(perf_counter_ns() - started)
        step = median(durations) / (SCHEDULES * STEPS)
        print(f"{count:4} {name:7} {step / 1000:9.1f} µs a step {ROWS * (1 + accumulate) * 1e9 / step:12.0f} rows/s")
    return work.digest()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--accumulate", action="store_true", help="train on two routes per optimizer step")
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="sgd")
    parser.add_argument("--momentum", type=float, default=0.0, help="how much of the last step SGD keeps")
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5, 10), help="fail where Python takes more percent of the CPU")
    options = parser.parse_args()
    settings = options.optimizer, options.momentum, options.accumulate
    found = {}
    for count in SIZES:
        found[count] = {measure(count, form, *settings) for form in FORMS}
        if len(found[count]) != 1:
            raise RuntimeError(f"many steps in a call and single ones train {count} experts differently")
    if not options.cpu_budget:
        return
    with TemporaryDirectory() as directory:
        clocks = _library_budget.build(directory)
        budget = _cpu_budget.Budget(clocks, options.cpu_budget)
        with _library_budget.timed(clocks):
            for count in SIZES:
                if {measure(count, form, *settings, budget) for form in FORMS} != found[count]:
                    raise RuntimeError(f"the clocks changed what {count} experts learn")
    if not budget.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

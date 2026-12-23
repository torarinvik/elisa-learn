"""Check ordered context updates against separate row calls and time those that one call takes."""

from __future__ import annotations

from array import array
from math import isfinite
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from elisa_learn.objectives import SquaredError
from elisa_learn.plasticity import ContextAdapters

from .. import _cpu_budget, _library_budget
from .forgetting import BATCH, Rules
from .harness import learner

if TYPE_CHECKING:
    from elisa_learn import SignalTrainer
    from elisa_learn._types import Floats
    from .._cpu_budget import Budget

BATCHES = 128


def gates_only(trainer: SignalTrainer, gates: ContextAdapters, inputs: array[float], targets: array[float],
               context: int) -> None:
    """Fit a context by its gates, and leave the weights to the others."""
    signals = trainer.rows(inputs, gates=gates.packed_gates([context] * BATCH))[:]
    for place, target in enumerate(targets):
        signals[place] = target - signals[place]
    trainer.backward(signals)
    gates.learn(0.1)
    trainer._gradients = None


def measure(width: int, budget: Budget, repeats: int) -> None:
    world = Rules(5)
    batches = [world.rows(1) for _ in range(BATCHES)]
    inputs = array("f", (value for x, _ in batches for value in x))
    targets = array("f", (value for _, y in batches for value in y))
    contexts = array("I", [1]) * (BATCH * BATCHES)
    objective = SquaredError()
    reference, native = (ContextAdapters(learner((Rules.WIDTH, width, 1), seed=5), 2) for _ in range(2))

    def packed() -> Floats:
        return native.fit(inputs, targets, contexts, objective, batch=BATCH, eta=0.1)

    budget.check(f"context fit width={width}", "fitting_fit", packed, repeats)
    for _ in range(repeats):
        for x, y in batches:
            gates_only(reference._trainer, reference, x, y, 1)
    if reference.tables != native.tables or not all(isfinite(value) for table in native.tables.values() for value in table):
        raise RuntimeError("packed context fitting changed the gate updates")


def main() -> None:
    with TemporaryDirectory() as directory:
        clocks = _library_budget.build(directory)
        budget = _cpu_budget.Budget(clocks)
        with _library_budget.timed(clocks):
            for width in (48, 256):
                measure(width, budget, 5)


if __name__ == "__main__":
    main()

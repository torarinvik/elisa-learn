"""Check ordered context updates against separate row calls and time both paths."""

from __future__ import annotations

import argparse
import os
from array import array
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from unittest.mock import patch

from elisa_learn import _cpu
from elisa_learn.objectives import SquaredError
from elisa_learn.plasticity import ContextAdapters

from .. import _cpu_budget
from .forgetting import BATCH, Rules
from .harness import learner

if TYPE_CHECKING:
    from elisa_learn import SignalTrainer
    from elisa_learn._types import Floats
    from .._cpu_budget import Budget

SEPARATE = ("gather_contexts", "run_block", "fill_values", "copy_scaled", "reverse_block", "adapt_contexts")
ENTRIES = (*SEPARATE, "fit_contexts")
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

    def separate() -> None:
        for x, y in batches:
            gates_only(reference._trainer, reference, x, y, 1)

    def packed() -> Floats:
        return native.fit(inputs, targets, contexts, objective, batch=BATCH, eta=0.1)

    name = f"context fit width={width}"
    budget.check(name, "fit_contexts", packed, repeats)
    budget.check(f"separate width={width}", "adapt_contexts", separate, repeats,
                 expected_calls=dict.fromkeys(SEPARATE, BATCHES), form=("reference", name))
    if reference.tables != native.tables or not all(isfinite(value) for table in native.tables.values() for value in table):
        raise RuntimeError("packed context fitting changed the gate updates")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=os.environ.get("ELISAC", "elisac-stage1"))
    parser.add_argument("--cpu-budget", type=int, choices=(1, 5, 10), required=True)
    options = parser.parse_args()
    source = Path(__file__).resolve().parents[2] / "src/cpu.elisa"
    with TemporaryDirectory() as directory:
        extension, clock = _cpu_budget.build(options.compiler, directory, source, "_cpu", ENTRIES)
        budget = _cpu_budget.Budget(clock, options.cpu_budget)
        with patch.multiple(_cpu, **{name: getattr(extension, name) for name in ENTRIES}):
            for width in (48, 256):
                measure(width, budget, 5)
        return 0 if budget.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Train, evaluate, and resume deterministic supervised linear regression."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Literal, TypedDict

from elisa_learn import DenseGLE, MultilayerGLE


class Dynamics(TypedDict):
    dt: float
    tau_m: float
    tau_r: float


DYNAMICS: Dynamics = {"dt": 1., "tau_m": 1., "tau_r": 1.}
BATCH_SIZE = 16


def dataset(seed: int, steps: int) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    generator = Random(seed)
    inputs = [[[generator.uniform(-1., 1.), generator.uniform(-1., 1.)]
               for _ in range(BATCH_SIZE)] for _ in range(steps)]
    targets = [[[1.5 * x - .75 * y + .25] for x, y in batch] for batch in inputs]
    return inputs, targets


def main(device: Literal["cpu", "metal", "cuda", "rocm"] = "cpu") -> None:
    model = MultilayerGLE([
        DenseGLE(BATCH_SIZE, 2, 3, [1., 0., 0., 1., .5, .5]),
        DenseGLE(BATCH_SIZE, 3, 1, [.1, -.1, .1]),
    ], device=device)
    inputs, targets = dataset(99, 96)
    held_out_inputs, held_out_targets = dataset(199, 32)
    frozen = MultilayerGLE.from_state_dict(model.state_dict(), device=device)
    frozen.train(inputs, targets, eta=0., **DYNAMICS)
    frozen_loss = frozen.train(held_out_inputs, held_out_targets, eta=0., **DYNAMICS)
    first_loss = model.train(inputs[:48], targets[:48], eta=.08, **DYNAMICS)
    with TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "regression.json"
        checkpoint.write_text(json.dumps(model.state_dict(), allow_nan=False), encoding="utf-8")
        resumed = MultilayerGLE.from_state_dict(json.loads(checkpoint.read_text(encoding="utf-8")),
                                                 device=device)
    second_loss = resumed.train(inputs[48:], targets[48:], eta=.08, **DYNAMICS)
    held_out_loss = resumed.train(held_out_inputs, held_out_targets, eta=0., **DYNAMICS)
    print(f"Training MSE {first_loss:.6f} → {second_loss:.6f} across checkpoint")
    print(f"Held-out MSE {held_out_loss:.6f} trained, {frozen_loss:.6f} frozen control")
    if held_out_loss >= frozen_loss:
        raise RuntimeError("trained model did not improve held-out error")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "rocm"), default="cpu")
    main(parser.parse_args().device)

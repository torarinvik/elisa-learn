"""Compare the speed, memory, and updates of long-context prediction trainers."""

from __future__ import annotations

import argparse
from array import array
from hashlib import sha256
import json
from math import isclose, isqrt
from random import Random
import resource
import subprocess
import sys
from time import perf_counter
from typing import Any

from elisa_learn import SuccessorPredictor

OBSERVATION_WIDTH = 3
ACTIONS = 3
FEATURES = 2


def sequence(seed: int, steps: int, batch: int) -> tuple[memoryview[float], memoryview[int], memoryview[float]]:
    generator = Random(seed)
    observations = array("f", [0.0]) * (steps * batch * OBSERVATION_WIDTH)
    targets = array("f", [0.0]) * (steps * batch * FEATURES)
    actions = array("I", [0]) * (steps * batch)
    gap = max(8, steps // 16)
    for time in range(0, steps - 2, gap):
        for row in range(batch):
            start = (time * batch + row) * OBSERVATION_WIDTH
            observations[start:start + OBSERVATION_WIDTH] = array("f", (generator.random(), 0.0, 1.0))
        observed = min(steps - 1, time + gap - 1)
        actions[observed * batch:(observed + 1) * batch] = array("I", (1 + generator.randrange(ACTIONS) for _ in range(batch)))
        start = observed * batch * FEATURES
        targets[start:start + batch * FEATURES] = array("f", (generator.random() for _ in range(batch * FEATURES)))
    # The last observed consequence can credit every earlier frame.
    actions[-batch:] = array("I", (1 + row % ACTIONS for row in range(batch)))
    actions = memoryview(actions).cast("B").cast("I", (steps, batch))
    return (memoryview(observations).cast("B").cast("f", (steps, batch, OBSERVATION_WIDTH)), actions,
            memoryview(targets).cast("B").cast("f", (steps, batch, FEATURES)))


def measure(seed: int, steps: int, batch: int, width: int, checkpoint: int | None, repeats: int, *,
            forward: bool = False, include_state: bool = False) -> dict[str, Any]:
    observations, actions, targets = sequence(seed, steps, batch)
    model = SuccessorPredictor(batch, OBSERVATION_WIDTH, (width,), ACTIONS, FEATURES, seed=seed,
                               dt=0.125, tau_m=max(0.125, steps * 0.008), tau_r=0.125)
    options: dict[str, Any] = {} if checkpoint is None else {"checkpoint_steps": checkpoint}
    if forward:
        options["temporal_credit"] = "forward"
    started = perf_counter()
    losses = [model.train_blocks(observations, actions, targets, block=steps, eta=0.003, start=True, encoded_actions=True, **options)
              for _ in range(repeats)]
    elapsed = perf_counter() - started
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    neurons = batch * (width + ACTIONS * FEATURES)
    parameters = (OBSERVATION_WIDTH + 1) * width + (width + 1) * ACTIONS * FEATURES
    tape_frames = steps if checkpoint is None or checkpoint >= steps else checkpoint + (steps - 1) // checkpoint + 2
    workspace = (16 * batch * (OBSERVATION_WIDTH + 1) + 4 * (parameters + (ACTIONS + 1) * FEATURES)
                 if forward else 4 * (neurons * (tape_frames + 2) + parameters))
    state = model.network.state_dict()
    record = dict(seed=seed, steps=steps, batch=batch, hidden_width=width, repeats=repeats,
                  checkpoint_steps=checkpoint, temporal_credit="forward" if forward else "reverse",
                  seconds=elapsed, peak_rss_bytes=rss, workspace_bytes=workspace,
                  losses=losses, state_sha256=sha256(repr(state).encode()).hexdigest())
    if include_state:
        fields = ("weights", "bias", "soma", "rates", "error_state", "errors", "velocity", "second_moment")
        record["state"] = [{field: list(layer[field]) for field in fields if field in layer}
                           for layer in state["layers"]]
    return record


def compare_forward(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, dict[str, Any]]:
    differences = {}
    reference, recorded = baseline.pop("state"), candidate.pop("state")
    if len(reference) != len(recorded):
        raise RuntimeError("forward and reverse produced a different number of layers")
    for expected, actual in zip(reference, recorded):
        if expected.keys() != actual.keys():
            raise RuntimeError("forward and reverse produced different state fields")
        for field, values in expected.items():
            if len(values) != len(actual[field]):
                raise RuntimeError(f"forward and reverse produced different sizes for {field}")
            for first, second in zip(values, actual[field]):
                if not isclose(first, second, rel_tol=2e-4, abs_tol=2e-5):
                    raise RuntimeError(f"forward and reverse updates disagree in {field}: {first}, {second}")
                differences[field] = max(differences.get(field, 0.0), abs(first - second))
    for first, second in zip(baseline["losses"], candidate["losses"]):
        if not isclose(first, second, rel_tol=2e-4, abs_tol=2e-5):
            raise RuntimeError(f"forward and reverse prediction losses disagree: {first}, {second}")
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("pair", "all", "full", "checkpointed", "forward"), default="pair")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--checkpoint-steps", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--state", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    checkpoint = isqrt(args.steps) if args.checkpoint_steps is None and args.steps > 0 else args.checkpoint_steps
    if not checkpoint or min(args.steps, args.batch, args.width, args.seeds, args.repeats, checkpoint) < 1:
        parser.error("sequence and run sizes must be positive")
    if args.arm not in ("pair", "all"):
        print(json.dumps(measure(args.seed, args.steps, args.batch, args.width,
                                 checkpoint if args.arm == "checkpointed" else None, args.repeats,
                                 forward=args.arm == "forward", include_state=args.state)))
        return
    for seed in range(args.seed, args.seed + args.seeds):
        rows = {}
        arms = ("full", "checkpointed", "forward") if args.arm == "all" else ("full", "checkpointed")
        for arm in arms:
            command = [sys.executable, __file__, "--arm", arm, "--seed", str(seed), "--steps", str(args.steps),
                       "--batch", str(args.batch), "--width", str(args.width), "--repeats", str(args.repeats),
                       "--checkpoint-steps", str(checkpoint)]
            if args.arm == "all" and arm != "checkpointed":
                command.append("--state")
            rows[arm] = json.loads(subprocess.check_output(command, text=True))
        baseline, checkpointed = rows["full"], rows["checkpointed"]
        if (baseline["losses"], baseline["state_sha256"]) != (checkpointed["losses"], checkpointed["state_sha256"]):
            raise RuntimeError("checkpointed update changed the full-tape result")
        if args.arm == "all":
            rows["forward_max_difference"] = compare_forward(baseline, rows["forward"])
        print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()

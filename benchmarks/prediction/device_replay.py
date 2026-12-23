"""Compare host-supplied and GPU-resident action-conditioned history replay."""

from __future__ import annotations

import argparse
import json
from math import isclose
from random import Random
from time import perf_counter
from typing import TYPE_CHECKING, Any, Union

from elisa_learn import SuccessorPredictor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from elisa_learn._types import Device, Dynamics

    # The frames, the executed actions and the outcomes of each example, step by step.
    Histories = tuple[list[list[tuple[float, ...]]], list[list[Union[int, None]]], list[list[tuple[float, ...]]]]

WIDTH, FEATURES, BATCH = 12, 8, 16
TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.75, "tau_r": 0.125}


def histories(generator: Random, count: int, steps: int, actions: int) -> Histories:
    frames, executed, targets = [], [], []
    for _ in range(count):
        cue = generator.choice((-1.0, 1.0))
        action = generator.randrange(actions)
        rows = [tuple(generator.uniform(-0.2, 0.2) if time or coordinate else cue for coordinate in range(WIDTH))
                for time in range(steps)]
        outcome = tuple(cue * (1.0 if (action + coordinate) % 2 else -1.0) for coordinate in range(FEATURES))
        frames.append(rows)
        executed.append([None] * (steps - 1) + [action])
        targets.append([(0.0,) * FEATURES] * (steps - 1) + [outcome])
    return frames, executed, targets


def sampled(values: Sequence[Sequence[Any]], batch: list[int] | range,
            steps: int) -> list[list[int | tuple[float, ...] | None]]:
    return [[values[number][step] for number in batch] for step in range(steps)]


def create(device: Device, actions: int, seed: int) -> SuccessorPredictor:
    return SuccessorPredictor(BATCH, WIDTH, (24, 16), actions, FEATURES, device=device, seed=seed, **TIMING)


def audit(device: Device, seed: int, examples: int, steps: int, actions: int, updates: int,
          max_batches: int) -> dict[str, Any]:
    random = Random(seed)
    data = histories(random, examples, steps, actions)
    evaluation = histories(random, BATCH, steps, actions)
    batches = [random.choices(range(examples), k=BATCH) for _ in range(updates)]
    warm = create(device, actions, seed)
    warm.train_blocks(*(sampled(values, batches[0], steps) for values in data),
                      block=steps, start=True, eta=0.008)
    del warm

    results: dict[str, Any]
    results, weights = {}, []
    for arm in ("host_batches", "device_replay"):
        model = create(device, actions, seed)
        started = perf_counter()
        kept = model.keep_replay(*data) if arm == "device_replay" else None
        uploaded = perf_counter()
        if kept is not None:
            losses = model.train_replay(kept, batches, eta=0.008, max_batches=max_batches)
            payload = kept.device_bytes + 4 * BATCH * len(batches)
        else:
            losses = tuple(model.train_blocks(*(sampled(values, batch, steps) for values in data),
                                              block=steps, eta=0.008, start=True) for batch in batches)
            payload = 4 * len(batches) * BATCH * steps * (WIDTH + actions * FEATURES)
        stopped = perf_counter()
        owned = model.network.device_metrics["allocated_bytes"]
        # Evaluate the same new histories with zero learning rate and fresh state on the training device.
        state = model.network.state_dict()
        weights.append(tuple(value for layer in state["layers"] for key in ("weights", "bias") for value in layer[key]))
        valid = range(BATCH)
        held_out = model.train_blocks(*(sampled(values, valid, steps) for values in evaluation),
                                      block=steps, eta=0.0, optimizer="sgd", start=True)
        results[arm] = dict(wall_seconds=stopped - started, upload_seconds=uploaded - started,
                            replay_seconds=stopped - uploaded, input_payload_bytes=payload,
                            replay_store_bytes=0 if kept is None else kept.device_bytes,
                            training_device_bytes=owned + (0 if kept is None else kept.device_bytes),
                            held_out_mse=held_out, losses=losses)
        del model, kept
    reference, replay = results["host_batches"], results["device_replay"]
    paired_error = max(abs(first - second) for first, second in zip(reference["losses"], replay["losses"]))
    parameter_error = max(abs(first - second) for first, second in zip(*weights))
    if parameter_error > 5e-5 or not isclose(reference["held_out_mse"], replay["held_out_mse"], abs_tol=5e-5):
        raise RuntimeError("GPU replay changed the matched training result")
    for arm in results.values():
        del arm["losses"]
    return dict(device=device, seed=seed, examples=examples, steps=steps, actions=actions, updates=updates,
                max_batch_loss_difference=paired_error, max_parameter_difference=parameter_error, **results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("metal", "cuda", "rocm"), default="metal")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--examples", type=int, default=256)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--actions", type=int, default=64)
    parser.add_argument("--updates", type=int, default=128)
    parser.add_argument("--max-batches", type=int, default=16)
    args = parser.parse_args()
    if min(args.examples, args.steps, args.actions, args.updates, args.seeds, args.max_batches) < 1:
        parser.error("scenario and replay sizes must be positive")
    for seed in range(args.seed, args.seed + args.seeds):
        print(json.dumps(audit(args.device, seed, args.examples, args.steps, args.actions, args.updates,
                               args.max_batches)), flush=True)


if __name__ == "__main__":
    main()

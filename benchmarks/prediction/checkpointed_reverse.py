"""Measure training tape memory and verify exact long-context prediction updates."""

import argparse
from array import array
from hashlib import sha256
import json
from math import isqrt
from random import Random
import resource
import subprocess
import sys
from time import perf_counter

from elisa_latent_equilibrium import SuccessorPredictor

OBSERVATION_WIDTH = 3
ACTIONS = 3
FEATURES = 2


def sequence(seed, steps, batch):
    generator = Random(seed)
    observations = array("f", [0.0]) * (steps * batch * OBSERVATION_WIDTH)
    targets = array("f", [0.0]) * (steps * batch * FEATURES)
    actions = [(None,) * batch] * steps
    gap = max(8, steps // 16)
    for time in range(0, steps - 2, gap):
        for row in range(batch):
            start = (time * batch + row) * OBSERVATION_WIDTH
            observations[start:start + OBSERVATION_WIDTH] = array("f", (generator.random(), 0.0, 1.0))
        observed = min(steps - 1, time + gap - 1)
        actions[observed] = tuple(generator.randrange(ACTIONS) for _ in range(batch))
        start = observed * batch * FEATURES
        targets[start:start + batch * FEATURES] = array("f", (generator.random() for _ in range(batch * FEATURES)))
    # The last observed consequence can credit every earlier frame.
    actions[-1] = tuple(row % ACTIONS for row in range(batch))
    return (memoryview(observations).cast("B").cast("f", (steps, batch, OBSERVATION_WIDTH)), actions,
            memoryview(targets).cast("B").cast("f", (steps, batch, FEATURES)))


def measure(seed, steps, batch, width, checkpoint, repeats):
    observations, actions, targets = sequence(seed, steps, batch)
    model = SuccessorPredictor(batch, OBSERVATION_WIDTH, (width,), ACTIONS, FEATURES, seed=seed,
                               dt=0.125, tau_m=max(0.125, steps * 0.008), tau_r=0.125)
    options = {} if checkpoint is None else {"checkpoint_steps": checkpoint}
    started = perf_counter()
    losses = [model.train_blocks(observations, actions, targets, block=steps, eta=0.003, start=True, **options)
              for _ in range(repeats)]
    elapsed = perf_counter() - started
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    neurons = batch * (width + ACTIONS * FEATURES)
    parameters = (OBSERVATION_WIDTH + 1) * width + (width + 1) * ACTIONS * FEATURES
    tape_frames = steps if checkpoint is None or checkpoint >= steps else checkpoint + (steps - 1) // checkpoint + 2
    return dict(seed=seed, steps=steps, batch=batch, hidden_width=width, repeats=repeats, checkpoint_steps=checkpoint,
                seconds=elapsed, peak_rss_bytes=rss, workspace_bytes=4 * (neurons * (tape_frames + 2) + parameters),
                losses=losses, state_sha256=sha256(repr(model.network.state_dict()).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("pair", "full", "checkpointed"), default="pair")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--checkpoint-steps", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    checkpoint = isqrt(args.steps) if args.checkpoint_steps is None and args.steps > 0 else args.checkpoint_steps
    if not checkpoint or min(args.steps, args.batch, args.width, args.seeds, args.repeats, checkpoint) < 1:
        parser.error("sequence and run sizes must be positive")
    if args.arm != "pair":
        print(json.dumps(measure(args.seed, args.steps, args.batch, args.width,
                                 checkpoint if args.arm == "checkpointed" else None, args.repeats)))
        return
    for seed in range(args.seed, args.seed + args.seeds):
        rows = []
        for arm in ("full", "checkpointed"):
            data = subprocess.check_output(
                [sys.executable, __file__, "--arm", arm, "--seed", str(seed), "--steps", str(args.steps),
                 "--batch", str(args.batch), "--width", str(args.width), "--repeats", str(args.repeats),
                 "--checkpoint-steps", str(checkpoint)], text=True)
            rows.append(json.loads(data))
        baseline, candidate = rows
        if (baseline["losses"], baseline["state_sha256"]) != (candidate["losses"], candidate["state_sha256"]):
            raise RuntimeError("checkpointed update changed the full-tape result")
        print(json.dumps({"full": baseline, "checkpointed": candidate}), flush=True)


if __name__ == "__main__":
    main()

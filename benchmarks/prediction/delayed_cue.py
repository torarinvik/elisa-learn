"""Measure the value of predictive EVLE features with rewards delayed past a forced wait."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter
from typing import TYPE_CHECKING, Any

from elisa_learn import ActorCritic, SuccessorPredictor

if TYPE_CHECKING:
    from elisa_learn._types import Device, Dynamics

ARMS = ("frozen", "reward_trained", "unconditioned", "conditioned", "conditioned_two_horizons", "effect_policy", "effect_policy_two_horizons")
# The arms whose hidden layer starts from random weights, without learning to predict first.
UNPREDICTIVE = ("frozen", "reward_trained")
TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.75, "tau_r": 0.125}
WIDTH = 10
BATCH = 16
PRETRAIN = 128
THRESHOLD = 0.8
EVALUATE_EVERY = 32
BLANK = (0.0,) * WIDTH


def episode(generator: Random, *, held_out: bool = False,
            hidden_cue: bool = False) -> tuple[list[tuple[float, ...]], int]:
    """The final decision screen is constant. The earlier cue selects one of two ports."""
    correct = generator.randrange(2)
    delay = generator.randint(3, 6) if held_out else generator.randint(2, 5)
    layout = (0.55 if held_out else -0.55) * generator.choice((0.75, 1.0))
    cue = 0.0 if hidden_cue else (correct * 2 - 1) * 0.6
    first = (cue, layout, *(generator.uniform(-0.8, 0.8) for _ in range(WIDTH - 2)))
    distractors = [(0.0, layout, *(generator.uniform(-0.28, 0.28) for _ in range(WIDTH - 2)))
                   for _ in range(delay)]
    return [first, *distractors, BLANK], correct


def outcome_screens(port: int, correct: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    first = (1.0 if port == correct else -1.0, *BLANK[1:])
    second = (first[0], 2.0 * correct - 1.0, *BLANK[2:])
    return first, second


def predictor(actions: int, batch: int, seed: int, device: Device, horizons: int = 1) -> SuccessorPredictor:
    return SuccessorPredictor(batch, WIDTH, (8,), actions, horizons, seed=seed, device=device, **TIMING)


def pretrain(model: SuccessorPredictor, seed: int, conditioned: bool, horizons: int, replay_passes: int,
             temporal_credit: str) -> tuple[int, int]:
    generator, explorer = Random(seed), Random(seed + 10000)
    interactions = peak_device = 0
    batches = []
    for _ in range(PRETRAIN // BATCH):
        cases = [episode(generator) for _ in range(BATCH)]
        longest = max(len(frames) for frames, _ in cases)
        observations, actions, targets = [], [], []
        ports = [explorer.randrange(2) for _ in cases]
        interactions += sum(len(frames) + 2 for frames, _ in cases)
        for step in range(longest):
            observations.append([frames[step] if step < len(frames) else BLANK for frames, _ in cases])
            actions.append([(port if conditioned else 0) if step == len(frames) - 1 else None
                            for (frames, _), port in zip(cases, ports)])
            # The next screen shows which room opened. At the second horizon the outcome screen
            # also reveals the requested room, after the agent has committed to its choice.
            targets.append([tuple(screen[horizon] for horizon, screen in enumerate(outcome_screens(port, correct))
                                  if horizon < horizons)
                            for (_, correct), port in zip(cases, ports)])
        batches.append((observations, actions, targets))
    credit: dict[str, Any] = {} if temporal_credit == "reverse" else {"temporal_credit": temporal_credit}
    for _ in range(replay_passes):
        explorer.shuffle(batches)
        for observations, actions, targets in batches:
            model.train_blocks(observations, actions, targets, block=len(observations), eta=0.025, start=True, **credit)
            metrics = model.network.device_metrics
            if metrics is not None:
                peak_device = max(peak_device, metrics["allocated_bytes"])
    return interactions, peak_device


def model_contrast(model: SuccessorPredictor) -> dict[str, float]:
    generator = Random(36820)
    matches, error = 0, 0.0
    for _ in range(128):
        frames, correct = episode(generator, held_out=True)
        model.reset_state()
        rates = model.encode(frames)
        hidden = tuple(rates[-1, 0, feature] for feature in range(rates.shape[-1]))
        first, second = model.predict(hidden)
        matches += int(second[0] > first[0]) == correct
        error += sum((branch[0] - (1.0 if port == correct else -1.0)) ** 2
                     for port, branch in enumerate((first, second)))
    model.reset_state()
    return {"room_mse": error / 256, "preferred_room_accuracy": matches / 128}


def actor(model: SuccessorPredictor, seed: int, arm: str, rate: float) -> ActorCritic:
    options: dict[str, Any] = {}
    if arm.startswith("effect_policy"):
        options.update(action_features=-1)
    if arm == "reward_trained":
        options.update(hidden_learning_rate=0.1, lambda_hidden=0.9)
    return ActorCritic(model.network, 2, actor_learning_rate=rate, critic_learning_rate=0.01,
                       lambda_actor=0.9, lambda_critic=0.0, gamma=1.0, seed=seed, **options, **TIMING)


def play(agent: ActorCritic, frames: list[tuple[float, ...]], correct: int, times: list[float]) -> bool:
    started = perf_counter()
    decision = agent.select_action(frames)
    times.append(perf_counter() - started)
    paid = decision.action == correct
    # Outcome is visible at the next observation, but reward is reported after a forced action.
    room, result = outcome_screens(decision.action, correct)
    agent.report_reward(0.0, [room])
    agent.select_action(available_actions=(0,))
    agent.report_reward(1.0 if paid else -1.0, [result], terminated=True)
    return paid


def score(model: SuccessorPredictor, agent: ActorCritic, *, cue: bool = True, flip: bool = False, held_out: bool = True,
          effect_policy: bool = False, evaluation_seed: int = 84317) -> float:
    fixed = Random(evaluation_seed)
    tests = [episode(fixed, held_out=held_out, hidden_cue=not cue) for _ in range(128)]
    correct_choices = 0
    for frames, correct in tests:
        model.reset_state()
        rates = model.encode(frames)
        hidden = tuple(rates[-1, 0, feature] for feature in range(rates.shape[-1]))
        scores = agent.policy_probabilities(hidden, effects=model.predict(hidden) if effect_policy else None)
        correct_choices += int(scores[1] > scores[0]) == (correct ^ flip)
    model.reset_state()
    return correct_choices / len(tests)


def train_actor(model: SuccessorPredictor, agent: ActorCritic, seed: int, count: int, *, transfer: bool = False,
                first_steps: int = 0, effect_policy: bool = False,
                evaluation_seed: int = 84317) -> tuple[int | None, list[dict[str, float]], list[float], float]:
    generator = Random(seed)
    times, milestones = [], []
    interactions = first_steps
    started = perf_counter()
    first_hit = None
    evaluation_seconds = 0.0
    for episode_count in range(1, count + 1):
        frames, correct = episode(generator, held_out=transfer)
        play(agent, frames, correct ^ transfer, times)
        interactions += len(frames) + 2
        if episode_count % EVALUATE_EVERY == 0 or episode_count == count:
            evaluated = perf_counter()
            accuracy = score(model, agent, flip=transfer, effect_policy=effect_policy, evaluation_seed=evaluation_seed)
            elapsed = evaluated - started - evaluation_seconds
            evaluation_seconds += perf_counter() - evaluated
            milestones.append((interactions, episode_count, elapsed, accuracy))
            if first_hit is None and accuracy >= THRESHOLD:
                first_hit = milestones[-1]
    return first_hit, milestones, times, perf_counter() - started - evaluation_seconds


def run(arm: str, seed: int, device: Device, count: int, replay_passes: int, evaluation_seed: int,
        temporal_credit: str = "reverse", actor_rate: float = 0.35) -> dict[str, Any]:
    started = perf_counter()
    trained = None
    predictive = arm not in UNPREDICTIVE
    if not predictive:
        fixed = predictor(2, 1, seed, "cpu")
        initial_steps, peak_device = 0, 0
    else:
        conditioned = arm != "unconditioned"
        horizons = 2 if arm.endswith("two_horizons") else 1
        trained = predictor(2 if conditioned else 1, BATCH, seed, device, horizons)
        initial_steps, peak_device = pretrain(trained, seed, conditioned, horizons, replay_passes, temporal_credit)
        fixed = trained.with_batch(1, device="cpu")
    del trained
    preparation = perf_counter() - started
    effect_policy = arm.startswith("effect_policy")
    learner = actor(fixed, seed, arm, actor_rate)
    scoring: dict[str, Any] = dict(effect_policy=effect_policy, evaluation_seed=evaluation_seed)
    hit, curve, times, seconds = train_actor(fixed, learner, seed + 20000, count, first_steps=initial_steps, **scoring)
    contrast = model_contrast(fixed) if arm != "unconditioned" else None
    no_cue = score(fixed, learner, cue=False, **scoring)
    original = score(fixed, learner, held_out=False, **scoring)
    new_policy = actor(fixed, seed, arm, actor_rate)
    transfer, transfer_curve, _, transfer_seconds = train_actor(fixed, new_policy, seed + 30000, count,
                                                                transfer=True, **scoring)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    last_miss = max((i for i, row in enumerate(curve) if row[3] < THRESHOLD), default=-1)
    sustained = curve[last_miss + 1] if last_miss + 1 < len(curve) else None
    return {
        "arm": arm, "seed": seed, "evaluation_seed": evaluation_seed, "actor_rate": actor_rate,
        "training_device": device if predictive else None,
        "reward_free_episodes": PRETRAIN if predictive else 0,
        "replay_passes": replay_passes if predictive else 0,
        "temporal_credit": temporal_credit if predictive else None,
        "steps_to_80": None if hit is None else hit[0],
        "rewarded_episodes_to_80": None if hit is None else hit[1],
        "seconds_to_80": None if hit is None else preparation + hit[2],
        "sustained_steps_to_80": None if sustained is None else sustained[0],
        "sustained_seconds_to_80": None if sustained is None else preparation + sustained[2],
        "preparation_seconds": preparation, "training_seconds": preparation + seconds,
        "peak_rss_bytes": rss * (1 if sys.platform == "darwin" else 1024),
        "peak_evle_device_bytes": peak_device,
        "decision_median_us": median(times) * 1e6,
        "decision_p95_us": sorted(times)[min(int(len(times) * 0.95), len(times) - 1)] * 1e6,
        "successor_diagnostic": contrast, "held_out_success": curve[-1][3], "no_cue_success": no_cue, "original_layout_success": original,
        "transfer_episodes_to_80": None if transfer is None else transfer[1],
        "transfer_seconds": transfer_seconds, "transfer_curve": transfer_curve,
        "curve": [(steps, episodes, preparation + elapsed, accuracy) for steps, episodes, elapsed, accuracy in curve],
        "original_after_transfer": score(fixed, learner, held_out=False, **scoring),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "rocm"), default="cpu")
    parser.add_argument("--arm", choices=("all", *ARMS), default="all")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--evaluation-seed", type=int, default=84317)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=1536)
    parser.add_argument("--actor-rate", type=float, default=0.35)
    parser.add_argument("--replay-passes", type=int, default=1)
    parser.add_argument("--temporal-credit", choices=("reverse", "forward"), default="reverse")
    args = parser.parse_args()
    if min(args.seeds, args.episodes, args.replay_passes) < 1:
        parser.error("seeds, episodes and replay-passes must be positive")
    if args.temporal_credit == "forward" and args.device != "cpu" and args.arm not in UNPREDICTIVE:
        parser.error("forward temporal credit runs on the CPU backend")
    if args.arm != "all":
        print(json.dumps(run(args.arm, args.seed, args.device, args.episodes, args.replay_passes,
                             args.evaluation_seed, args.temporal_credit, args.actor_rate)))
        return
    for seed in range(args.seed, args.seed + args.seeds):
        for arm in ARMS:
            subprocess.run([sys.executable, str(Path(__file__)), "--device", args.device,
                            "--episodes", str(args.episodes), "--replay-passes", str(args.replay_passes),
                            "--evaluation-seed", str(args.evaluation_seed), "--seed", str(seed), "--arm", arm,
                            "--temporal-credit", args.temporal_credit, "--actor-rate", str(args.actor_rate)],
                           check=True)


if __name__ == "__main__":
    main()

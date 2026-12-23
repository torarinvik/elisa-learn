"""Can EVLE reach a requested effect using actions absent from its training log?"""

from __future__ import annotations

import argparse
from itertools import combinations, product
from dataclasses import dataclass
import json
import math
from random import Random
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter
from typing import TYPE_CHECKING, Union

from elisa_learn import ActorCritic, SuccessorPredictor

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Sequence

    from elisa_learn._types import Device, Dynamics

    # How far an action moves each component.
    Action = tuple[float, ...]
    # The frames, the executed actions and the outcomes of several steps, each one row for every example.
    Batch = tuple[list[list[tuple[float, ...]]], list[list[Union[int, None]]], list[list[tuple[float, ...]]]]

COMPONENTS = 5
INPUTS = COMPONENTS + 2
TRAIN_BATCH = 16
TRAIN_GROUPS = 24
TRAIN_STEPS = 5
BLANK = (0.0,) * INPUTS
TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.5, "tau_r": 0.125}
ARMS = ("direct", "sum_observed_predictions", "learn_composition")
PAIRS = tuple(combinations(range(COMPONENTS), 2))


def action_vectors(order: int) -> Iterator[Action]:
    for active in combinations(range(COMPONENTS), order):
        for signs in product((-1.0, 1.0), repeat=order):
            parts = dict(zip(active, signs))
            yield tuple(parts.get(axis, 0.0) for axis in range(COMPONENTS))


@dataclass(frozen=True)
class ActionSpace:
    observed: tuple
    unseen: tuple
    observed_ids: dict
    all_ids: dict
    interactions: bool

    @classmethod
    def from_order(cls, interactions: bool) -> ActionSpace:
        orders = tuple(tuple(action_vectors(order)) for order in range(5))
        first_unseen = 3 if interactions else 2
        observed = tuple(action for group in orders[:first_unseen] for action in group)
        unseen = orders[first_unseen:first_unseen + 2]
        return cls(observed, unseen, {action: index for index, action in enumerate(observed)},
                   {action: index for index, action in enumerate((*observed, *unseen[0], *unseen[1]))},
                   interactions)

    def describe(self, action: Action) -> Action:
        if not self.interactions:
            return action
        return (*action, *(action[left] * action[right] for left, right in PAIRS))


def cue(generator: Random, *, held_out: bool,
        visible: bool = True) -> tuple[list[tuple[float, ...]], tuple[float, ...]]:
    """Layout parity separates training and evaluation contexts."""
    prefix = tuple(generator.choice((-1.0, 1.0)) for _ in range(COMPONENTS - 1))
    context = (*prefix, math.prod(prefix) * (-1.0 if held_out else 1.0))
    delay = generator.randrange(2, 5) if held_out else generator.randrange(1, 4)
    signal = context if visible else (0.0,) * COMPONENTS
    frames = [(*signal, generator.uniform(-0.6, 0.6), generator.uniform(-0.6, 0.6))]
    frames.extend((*(0.0,) * COMPONENTS, generator.uniform(-0.5, 0.5), generator.uniform(-0.5, 0.5))
                  for _ in range(delay))
    return [*frames, BLANK], context


def outcome(context: Sequence[float], action: Action, interactions: bool) -> tuple[float, ...]:
    result = [0.2 * phase + direction * phase for phase, direction in zip(context, action)]
    if interactions:
        for left, right in PAIRS:
            feature = (left + 2 * right) % COMPONENTS
            result[feature] += 0.8 * context[left] * action[left] * action[right]
    return tuple(result)


def learning_batches(seed: int, space: ActionSpace, groups: int) -> Iterator[Batch]:
    generator = Random(seed)
    for group in range(groups):
        observations = [cue(generator, held_out=False) for _ in range(TRAIN_BATCH)]
        actions = [((group * TRAIN_BATCH + row) % len(space.observed)) for row in range(TRAIN_BATCH)]
        generator.shuffle(actions)
        frames = [[trajectory[step] if step < len(trajectory) else BLANK for trajectory, _ in observations]
                  for step in range(TRAIN_STEPS)]
        executed = [[action if step == len(trajectory) - 1 else None
                     for action, (trajectory, _) in zip(actions, observations)] for step in range(TRAIN_STEPS)]
        results = [outcome(context, space.observed[action], space.interactions)
                   for action, (_, context) in zip(actions, observations)]
        yield frames, executed, [results] * TRAIN_STEPS


def fitted(arm: str, seed: int, passes: int, space: ActionSpace, groups: int, device: Device, replay: bool,
           max_batches: int) -> tuple[SuccessorPredictor, int | None, int | None]:
    catalog_size = len(space.all_ids) if arm == "direct" else len(space.observed)
    descriptors = tuple(map(space.describe, space.observed)) if arm == "learn_composition" else None
    predictor = SuccessorPredictor(TRAIN_BATCH, INPUTS, (10,), catalog_size, COMPONENTS, seed=seed,
                                   action_descriptors=descriptors, device=device, **TIMING)
    batches = list(learning_batches(seed + 100, space, groups))
    random = Random(seed + 200)
    order = list(range(groups))
    kept = None
    payload = None
    if replay:
        examples = tuple([history for batch in batches for history in zip(*batch[field])] for field in range(3))
        kept = predictor.keep_replay(*examples)
        payload = kept.device_bytes + 4 * passes * groups * TRAIN_BATCH
    for _ in range(passes):
        random.shuffle(order)
        if kept is None:
            for group in order:
                observations, actions, targets = batches[group]
                predictor.train_blocks(observations, actions, targets, block=TRAIN_STEPS, eta=0.022, start=True)
        else:
            schedule = [range(group * TRAIN_BATCH, (group + 1) * TRAIN_BATCH) for group in order]
            predictor.train_replay(kept, schedule, eta=0.022, max_batches=max_batches)
    metrics = predictor.network.device_metrics
    if metrics is not None and payload is None:
        targets = catalog_size * COMPONENTS if descriptors is None else COMPONENTS + len(descriptors[0]) + 1
        payload = 4 * passes * groups * TRAIN_BATCH * TRAIN_STEPS * (INPUTS + targets)
    memory = None if metrics is None else metrics["allocated_bytes"] + (0 if kept is None else kept.device_bytes)
    return predictor.with_batch(1), payload, memory


def alternatives(correct: Action) -> Iterator[Action]:
    # Each distractor changes exactly one component, so correct planning needs the missing effect.
    for axis, direction in enumerate(correct):
        if direction:
            yield (*correct[:axis], -direction, *correct[axis + 1:])
    for source, direction in enumerate(correct):
        if not direction:
            continue
        for destination, occupied in enumerate(correct):
            if not occupied:
                adjusted = list(correct)
                adjusted[source], adjusted[destination] = 0.0, direction
                yield tuple(adjusted)


def reduced_action(action: Action, subset: Collection[int]) -> Action:
    return tuple(value if axis in subset else 0.0 for axis, value in enumerate(action))


def observed_terms(action: Action, space: ActionSpace) -> list[tuple[int, float]]:
    active = tuple(axis for axis, value in enumerate(action) if value)
    count = len(active)
    singles = [space.observed_ids[reduced_action(action, (axis,))] for axis in active]
    if space.interactions:
        pairs = [space.observed_ids[reduced_action(action, pair)] for pair in combinations(active, 2)]
        return [(0, (count - 1) * (count - 2) / 2),
                *((action_id, 2 - count) for action_id in singles),
                *((action_id, 1) for action_id in pairs)]
    return [(0, 1 - count), *((action_id, 1) for action_id in singles)]


def by_inclusion_exclusion(predictor: SuccessorPredictor, hidden: Sequence[float], options: Iterable[Action],
                           space: ActionSpace) -> list[tuple[float, ...]]:
    terms = [observed_terms(action, space) for action in options]
    needed = sorted({action_id for option in terms for action_id, _ in option})
    effects = dict(zip(needed, predictor.predict(hidden, actions=needed)))
    return [tuple(sum(effects[action_id][feature] * weight for action_id, weight in option)
                  for feature in range(COMPONENTS)) for option in terms]


def predict_options(predictor: SuccessorPredictor, arm: str, space: ActionSpace, hidden: Sequence[float],
                    options: Sequence[Action]) -> Sequence[Sequence[float]]:
    if arm == "learn_composition":
        return predictor.predict_descriptors(hidden, map(space.describe, options))
    if arm == "sum_observed_predictions":
        return by_inclusion_exclusion(predictor, hidden, options, space)
    return predictor.predict(hidden, actions=[space.all_ids[value] for value in options])


def last_activity(predictor: SuccessorPredictor, frames: list[tuple[float, ...]]) -> tuple[float, ...]:
    predictor.reset_state()
    rates = predictor.encode(frames)
    return tuple(rates[-1, 0, coordinate] for coordinate in range(rates.shape[-1]))


def evaluate(predictor: SuccessorPredictor, arm: str, space: ActionSpace, seed: int, cases: int, *,
             visible: bool = True, group: int | None = None) -> dict[str, float]:
    generator = Random(seed)
    errors, decisions, latencies = [], [], []
    for case in range(cases):
        frames, context = cue(generator, held_out=True, visible=visible)
        panel = case % 2 if group is None else group
        correct = generator.choice(space.unseen[panel])
        options = [correct, *generator.sample(list(alternatives(correct)), 3)]
        generator.shuffle(options)
        desired = outcome(context, correct, space.interactions)
        started = perf_counter()
        hidden = last_activity(predictor, frames)
        estimates = predict_options(predictor, arm, space, hidden, options)
        chosen = min(range(len(options)), key=lambda i: math.dist(estimates[i], desired))
        latencies.append(perf_counter() - started)
        decisions.append(options[chosen] == correct)
        errors.extend(math.dist(effect, outcome(context, action, space.interactions)) ** 2 / COMPONENTS
                      for action, effect in zip(options, estimates))
    return {"success": sum(decisions) / cases, "effect_mse": sum(errors) / len(errors),
            "median_us": median(latencies) * 1e6,
            "p95_us": sorted(latencies)[int(0.95 * cases)] * 1e6}


def preference_transfer(predictor: SuccessorPredictor, arm: str, space: ActionSpace, seed: int,
                        cases: int) -> dict[str, float]:
    """Teach a new preference by scalar reward, then test it on entirely unseen command combinations."""
    generator = Random(seed)
    catalog = tuple(space.all_ids)
    preference = tuple(generator.uniform(-1.0, 1.0) for _ in range(COMPONENTS))

    def effects(hidden: Sequence[float], available: Iterable[int]) -> Sequence[Sequence[float]]:
        return predict_options(predictor, arm, space, hidden, [catalog[action] for action in available])

    def reward(context: Sequence[float], action: int) -> float:
        observed = outcome(context, catalog[action], space.interactions)
        return sum(weight * value for weight, value in zip(preference, observed))

    predictor.reset_state()
    actor = ActorCritic(predictor.network, len(catalog), actor_learning_rate=0.24, critic_learning_rate=0.04,
                        action_features=effects, action_feature_width=COMPONENTS, seed=seed, **TIMING)
    episodes = 192
    started = perf_counter()
    for _ in range(episodes):
        frames, context = cue(generator, held_out=False)
        menu = generator.sample(range(len(space.observed)), 4)
        chosen = actor.select_action(frames, available_actions=menu)
        actor.report_reward(reward(context, chosen.action), terminated=True)
    train_seconds = perf_counter() - started

    successes, regret = 0, 0.0
    for case in range(cases):
        frames, context = cue(generator, held_out=True)
        panel = space.unseen[case % 2]
        menu = [space.all_ids[option] for option in generator.sample(panel, 4)]
        probabilities = actor.policy_probabilities(last_activity(predictor, frames), available_actions=menu)
        chosen = max(menu, key=probabilities.__getitem__)
        gap = max(reward(context, action) for action in menu) - reward(context, chosen)
        successes += gap <= 1e-9
        regret += gap
    return {"rewarded_episodes": episodes, "training_seconds": train_seconds, "success": successes / cases,
            "mean_regret": regret / cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("all", *ARMS), default="all")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--passes", type=int, default=8)
    parser.add_argument("--cases", type=int, default=128)
    parser.add_argument("--groups", type=int, default=TRAIN_GROUPS)
    parser.add_argument("--interactions", action="store_true")
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "rocm"), default="cpu")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--max-batches", type=int, default=32)
    args = parser.parse_args()
    if min(args.seeds, args.passes, args.cases, args.groups, args.max_batches) < 1:
        parser.error("seeds, passes, cases, groups and max-batches must be positive")
    if args.replay and args.device == "cpu":
        parser.error("--replay requires a GPU device")
    if args.arm == "all":
        for seed in range(args.seed, args.seed + args.seeds):
            for arm in ARMS:
                subprocess.run([sys.executable, "-m", "benchmarks.prediction.action_composition",
                                "--arm", arm, "--seed", str(seed), "--passes", str(args.passes),
                                "--cases", str(args.cases), "--groups", str(args.groups),
                                "--device", args.device, "--max-batches", str(args.max_batches),
                                *(["--replay"] if args.replay else []),
                                *(["--interactions"] if args.interactions else [])], check=True)
        return
    started = perf_counter()
    space = ActionSpace.from_order(args.interactions)
    model, payload, device_bytes = fitted(args.arm, args.seed, args.passes, space, args.groups,
                                         args.device, args.replay, args.max_batches)
    seconds = perf_counter() - started
    layers = model.network.layers
    seed = args.seed + 90100
    results = {"arm": args.arm, "seed": args.seed, "interactions": args.interactions,
               "device": args.device, "replay": args.replay, "input_payload_bytes": payload,
               "max_batches": args.max_batches if args.replay else None,
               "training_device_bytes": device_bytes, "training_seconds": seconds,
               "training_transitions": args.groups * TRAIN_BATCH,
               "parameters": sum(len(layer.weights) + len(layer.bias) for layer in layers),
               "held_out": {str(group + (3 if args.interactions else 2)):
                            evaluate(model, args.arm, space, seed, args.cases, group=group) for group in (0, 1)},
               "without_cue": evaluate(model, args.arm, space, seed, args.cases, visible=False),
               "preference_transfer": preference_transfer(model, args.arm, space, seed + 10000, args.cases)}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results["peak_rss_bytes"] = rss * (1 if sys.platform == "darwin" else 1024)
    print(json.dumps(results))


if __name__ == "__main__":
    main()

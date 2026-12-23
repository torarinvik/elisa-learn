"""Measure what a hidden layer learns from rewards that arrive after its actor's choice.

An arrow points left or right while a light flashes at random. The agent chooses a side, waits twice, and only
then learns whether it chose the arrow's. From a blind start the hidden layer sees only the light, so heads that
read it cannot do better than chance until the layer itself learns.
"""

from __future__ import annotations

import argparse
import json
from random import Random
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING, Any

from elisa_learn import ActorCritic, MultilayerGLE

if TYPE_CHECKING:
    from argparse import Namespace

    from elisa_learn._types import Dynamics

# Each arm's hidden learning rate, as a share of --hidden-rate, and its lambda_hidden.
ARMS = {"frozen": (0.0, 0.0), "no trace": (1.0, 0.0), "trace": (1.0, 0.9)}
TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.125, "tau_r": 0.125}
NEURONS = 8
WAITS = 2
TARGET = 0.9
EVALUATE_EVERY = 32
TESTS = 256


def network(seed: int, start: str) -> MultilayerGLE:
    model = MultilayerGLE.from_widths(1, (2, NEURONS, 1), seed=seed)
    if start == "blind":
        for neuron in range(NEURONS):
            model.layers[0].weights[2 * neuron] = 0.0
    return model


def screen(generator: Random, arrow: float) -> list[tuple[float, float]]:
    """One frame: the arrow, or nothing where it is zero, and the flashing light."""
    return [(arrow, generator.uniform(-1.0, 1.0))]


def play(agent: ActorCritic, generator: Random) -> None:
    right = generator.randrange(2)
    action = agent.select_action(screen(generator, 2.0 * right - 1.0)).action
    for _ in range(WAITS):
        agent.report_reward(0.0, screen(generator, 0.0))
        agent.select_action(available_actions=(0,))
    agent.report_reward(1.0 if action == right else -1.0, terminated=True)


def accuracy(model: MultilayerGLE, agent: ActorCritic, seed: int) -> float:
    """How often the likelier action is right on fresh screens. The model must be between episodes."""
    generator, correct = Random(seed), 0
    for test in range(TESTS):
        right = test % 2
        rates = model.run([screen(generator, 2.0 * right - 1.0)], [[(0.0,)]], eta=0.0, record_layer=0, **TIMING)
        left_mass, right_mass = agent.policy_probabilities(rates[0, 0, feature] for feature in range(NEURONS))
        correct += (right_mass > left_mass) == right
        model.reset_state()
    return correct / TESTS


def run(arm: str, seed: int, options: Namespace) -> dict[str, Any]:
    share, lambda_hidden = ARMS[arm]
    model = network(seed, options.start)
    agent = ActorCritic(model, 2, **TIMING, gamma=1.0, actor_learning_rate=options.actor_rate,
                        critic_learning_rate=options.critic_rate, lambda_actor=0.9, lambda_critic=0.9,
                        hidden_learning_rate=share * options.hidden_rate, lambda_hidden=lambda_hidden, seed=seed)
    generator = Random(seed + 10_000)
    seconds, reached, scored = 0.0, None, 0.0
    for episode in range(EVALUATE_EVERY, options.episodes + 1, EVALUATE_EVERY):
        started = perf_counter()
        for _ in range(EVALUATE_EVERY):
            play(agent, generator)
        seconds += perf_counter() - started
        scored = accuracy(model, agent, seed + 20_000)
        if reached is None and scored >= TARGET:
            reached = dict(interactions=episode * (WAITS + 1), seconds=seconds)
    return dict(arm=arm, seed=seed, start=options.start, accuracy=scored, reached=reached, seconds=seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", choices=("blind", "random"), default="blind")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--actor-rate", type=float, default=0.2)
    parser.add_argument("--critic-rate", type=float, default=0.02)
    parser.add_argument("--hidden-rate", type=float, default=0.1)
    options = parser.parse_args()
    for arm in ARMS:
        results = [run(arm, seed, options) for seed in range(options.seeds)]
        hits = [result["reached"] for result in results if result["reached"]]
        print(json.dumps(dict(
            arm=arm, start=options.start, median_accuracy=median(result["accuracy"] for result in results),
            lowest_accuracy=min(result["accuracy"] for result in results),
            reached_target=f"{len(hits)} of {options.seeds}",
            median_interactions_to_target=median(hit["interactions"] for hit in hits) if hits else None,
            median_seconds_to_target=median(hit["seconds"] for hit in hits) if hits else None,
            microseconds_per_interaction=1e6 * median(result["seconds"] for result in results)
            / (options.episodes * (WAITS + 1)))))


if __name__ == "__main__":
    main()

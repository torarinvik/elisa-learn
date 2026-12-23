"""Compare TD(0) and TD(lambda) on the same delayed-reward task and seeds."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from elisa_learn import ActorCritic, DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Device


def run(seed: int, trace_decay: float, episodes: int, device: Device) -> float:
    model = MultilayerGLE([DenseGLE(1, 1, 1, [1.0]), DenseGLE(1, 1, 1, [1.0])], device=device)
    agent = ActorCritic(model, 2, dt=0.125, tau_m=0.125, tau_r=0.125, gamma=1.0,
                        actor_learning_rate=0.2, critic_learning_rate=0.05,
                        lambda_actor=trace_decay, lambda_critic=trace_decay,
                        block=None if device == "cpu" else 2, seed=seed)
    choice_frames = [(0.0,), (0.0,), (1.0,)]
    wait_frames = [(0.0,), (0.0,), (0.0,)]
    for _ in range(episodes):
        choice = agent.select_action(choice_frames).action
        for _ in range(3):
            agent.report_reward(0.0, wait_frames)
            agent.select_action(available_actions=(0,))
        agent.report_reward(1.0 if choice == 1 else -1.0, terminated=True)
    return agent.select_action(choice_frames).probabilities[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "rocm"), default="cpu")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    seeds = range(5)
    print("Probability of choosing the rewarding action after training (seeds 0 through 4)")
    for trace_decay in (0.0, 0.9):
        probabilities = [run(seed, trace_decay, args.episodes, args.device) for seed in seeds]
        values = ", ".join(f"{value:.3f}" for value in probabilities)
        print(f"lambda={trace_decay:.1f}  mean={sum(probabilities) / len(probabilities):.3f}  seeds=[{values}]")


if __name__ == "__main__":
    main()

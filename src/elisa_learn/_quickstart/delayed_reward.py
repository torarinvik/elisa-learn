"""A matched-seed experiment using the public actor–critic API."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from time import perf_counter
from typing import TYPE_CHECKING, TypedDict

from .. import ActorCritic, DenseGLE, MultilayerGLE, build_fingerprint

if TYPE_CHECKING:

    from .._types import Device


CHOICE = [(0.0,), (0.0,), (1.0,)]
WAIT = [(0.0,), (0.0,), (0.0,)]
SEEDS = 5
MAX_WAIT = 12
MAX_EPISODES = 100
MAX_SEED = 999_999


class Series(TypedDict):
    """One learner's chance of the rewarding door before and after every trial, on average and for each seed."""
    trace_decay: float
    mean_probability: list[float]
    probability_by_seed: list[list[float]]


class Report(TypedDict):
    """What `compare` found."""
    experiment: str
    device: str
    build: str
    settings: dict[str, int | float]
    seeds: list[int]
    series: list[Series]
    training_seconds: float


@dataclass(frozen=True)
class Settings:
    """The adjustable conditions of the two-door task."""

    delay: int = 3
    episodes: int = 24
    trace_decay: float = 0.9
    seed: int = 0

    def __post_init__(self) -> None:
        for name, low, high in (("delay", 0, MAX_WAIT), ("episodes", 1, MAX_EPISODES), ("seed", 0, MAX_SEED)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer from {low} to {high}")
        if not 0.0 <= self.trace_decay <= 1.0:
            raise ValueError("trace decay must be between 0 and 1")


def learn(seed: int, trace_decay: float, episodes: int, device: Device, delay: int) -> list[float]:
    """Record the policy's reward-seeking probability before and after each trial."""
    model = MultilayerGLE([DenseGLE(1, 1, 1, [1.0]), DenseGLE(1, 1, 1, [1.0])], device=device)
    agent = ActorCritic(model, 2, dt=0.125, tau_m=0.125, tau_r=0.125, gamma=1.0,
                        actor_learning_rate=0.2, critic_learning_rate=0.05,
                        lambda_actor=trace_decay, lambda_critic=trace_decay,
                        block=None if device == "cpu" else 2, seed=seed)
    probabilities = [agent.policy_probabilities((1.0,))[1]]
    for _ in range(episodes):
        choice = agent.select_action(CHOICE).action
        hidden = agent.decision_features()
        for _ in range(delay):
            agent.report_reward(0.0, WAIT)
            agent.select_action(available_actions=(0,))
        agent.report_reward(1.0 if choice == 1 else -1.0, terminated=True)
        probabilities.append(agent.policy_probabilities(hidden)[1])
    return probabilities


def compare(settings: Settings, device: Device = "cpu") -> Report:
    """Run the same task twice, with the trace decay as the only changed setting."""
    build = build_fingerprint(device)
    seeds = list(range(settings.seed, settings.seed + SEEDS))
    started = perf_counter()
    results: list[Series] = []
    for decay in (0.0, settings.trace_decay):
        runs = [learn(seed, decay, settings.episodes, device, settings.delay) for seed in seeds]
        results.append({"trace_decay": decay, "mean_probability": list(map(mean, zip(*runs))),
                        "probability_by_seed": runs})
    return {"experiment": "delayed-reward/v1", "device": device, "build": build,
            "settings": asdict(settings), "seeds": seeds, "series": results,
            "training_seconds": perf_counter() - started}

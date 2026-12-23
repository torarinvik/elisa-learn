"""An actor's rules, written out in Python to compare the native ones with, and a look at the state those keep."""

from __future__ import annotations

from collections.abc import Sequence
from math import exp
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn import ActorCritic, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

# The actor's parts as `src/reward/actor_layout.elisa` numbers them.
RANDOM, POLICY, CRITIC, CRITIC_TRACES = 6, 7, 8, 10


def policy(agent: ActorCritic) -> memoryview[float]:
    """The live weights that score the actions."""
    return agent._part(POLICY)


def critic(agent: ActorCritic) -> memoryview[float]:
    """The live weights of the critics."""
    return agent._part(CRITIC)


def critic_traces(agent: ActorCritic, environment: int = 0) -> memoryview[float]:
    traces, size = agent._part(CRITIC_TRACES), len(critic(agent))
    return traces[environment * size:(environment + 1) * size]


def eligibility(agent: ActorCritic, environment: int = 0) -> memoryview[float]:
    """The live traces of the taught layers' weights and biases, which end what each environment keeps of them."""
    cells = memoryview(agent._actor[1])
    size = len(cells) // len(agent._models)
    traces = sum(len(layer.weights) + len(layer.bias) for layer in agent._models[0].layers[:agent._counts[7]])
    return cells[(environment + 1) * size - traces:(environment + 1) * size]  # type: ignore[return-value]  # FP64


def _untempered(word: int) -> int:
    """The state word of a Mersenne Twister that comes out as this one."""
    word ^= word >> 18
    word ^= word << 15 & 0xefc60000
    found = word
    for _ in range(4):
        found = word ^ found << 7 & 0x9d2c5680
    word = found & 0xffffffff
    return word ^ word >> 11 ^ word >> 22


def draw_next(agent: ActorCritic, value: float) -> None:
    """Make the actor's next random number this one, which is a multiple of 2**-53 from zero up to one."""
    whole = int(value * 2**53)
    generator = agent._part(RANDOM)
    generator[0], generator[1] = (float(_untempered(word)) for word in (whole >> 26 << 5, (whole & 2**26 - 1) << 6))
    # Where the generator has got to in its state.
    generator[624] = 0.0


class ReferenceActor:
    """Chooses and learns as an `ActorCritic` with one critic and frozen layers does, from the same random numbers."""

    def __init__(self, model: MultilayerGLE, actions: int, *, dt: float, tau_m: float, tau_r: float, gamma: float,
                 actor_learning_rate: float, critic_learning_rate: float, lambda_actor: float, lambda_critic: float,
                 environments: int, seed: int) -> None:
        self.timing: Dynamics = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}
        self.gamma, self.rates = gamma, (actor_learning_rate, critic_learning_rate)
        self.decays = gamma * lambda_actor, gamma * lambda_critic
        self.models = [model, *(model.with_batch(1) for _ in range(environments - 1))]
        width = len(model.layers[-2].rates) + 1
        self.actor, self.critic = [[0.0] * width for _ in range(actions)], [0.0] * width
        self.traces: list[Any] = [None] * environments
        self.seen: list[list[float]] = [[]] * environments
        self.pending: list[Any] = [None] * environments
        self.random = Random(seed)
        for environment in range(environments):
            self.rest(environment)

    def rest(self, environment: int) -> None:
        width = len(self.critic)
        self.traces[environment] = [[0.0] * width for _ in self.actor], [0.0] * width
        self.models[environment].reset_state()

    def advance(self, environment: int, inputs: list[Any]) -> list[float]:
        model = self.models[environment]
        model.run(inputs, [[[0.0] * len(model.layers[-1].rates)]] * len(inputs), eta=0.0, **self.timing)
        return [*model.layers[-2].rates, 1.0]

    def select_action(self, inputs: list[Any] | None = None, *, available_actions: Sequence[int],
                      environment: int) -> tuple[int, tuple[float, ...]]:
        features = self.seen[environment] if inputs is None else self.advance(environment, inputs)
        scores = [sum(w * x for w, x in zip(self.actor[action], features)) for action in available_actions]
        parts = [exp(score - max(scores)) for score in scores]
        probabilities = [0.0] * len(self.actor)
        for action, part in zip(available_actions, parts):
            probabilities[action] = part / sum(parts)
        action = available_actions[-1]
        if len(available_actions) > 1:
            left = self.random.random()
            for option in available_actions:
                left -= probabilities[option]
                if left < 0.0:
                    action = option
                    break
        self.pending[environment] = features, action, probabilities
        return action, tuple(probabilities)

    def report_reward(self, reward: float, inputs: list[Any], *, truncated: bool = False, environment: int) -> float:
        (features, action, probabilities), following = self.pending[environment], self.advance(environment, inputs)
        ahead, now = (sum(w * x for w, x in zip(self.critic, seen)) for seen in (following, features))
        delta = reward + self.gamma * ahead - now
        policy_traces, critic_trace = self.traces[environment]
        for option, (row, trace) in enumerate(zip(self.actor, policy_traces)):
            for place, feature in enumerate(features):
                trace[place] = self.decays[0] * trace[place] + ((option == action) - probabilities[option]) * feature
                row[place] += self.rates[0] * delta * trace[place]
        for place, feature in enumerate(features):
            critic_trace[place] = self.decays[1] * critic_trace[place] + feature
            self.critic[place] += self.rates[1] * delta * critic_trace[place]
        self.seen[environment] = following
        if truncated:
            self.rest(environment)
        return delta

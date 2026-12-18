from array import array
from collections.abc import Callable, Iterable, Mapping
from typing import Literal, NamedTuple, SupportsIndex

from .. import Buffer, MultilayerGLE, _Matrix, _Optimizer
from .._credit import RowTrainer
from ._actor_batch import BatchActorCritic as BatchActorCritic

_Rows = Iterable[float] | Iterable[Iterable[float]] | Buffer

class ActionDecision(NamedTuple):
    action: int
    probabilities: tuple[float, ...]

class Critic(NamedTuple):
    gamma: float
    weight: float = 0.0
    stream: str = "reward"
    learning_rate: float | None = None
    lambda_critic: float | None = None

class ActorCritic:
    def __init__(self, model: MultilayerGLE, actions: SupportsIndex, *, dt: float, tau_m: float, tau_r: float,
                 actor_learning_rate: float, critic_learning_rate: float, gamma: float = 0.99,
                 lambda_actor: float = 0.0, lambda_critic: float = 0.0, record_layer: SupportsIndex = -2,
                 block: SupportsIndex | None = None, environments: SupportsIndex = 1, seed: int = 0,
                 action_features: Callable[[tuple[float, ...], tuple[int, ...]], Iterable[Iterable[float]]]
                 | SupportsIndex | None = None, action_feature_width: SupportsIndex | None = None,
                 hidden_learning_rate: float = 0.0, lambda_hidden: float = 0.0, hidden_update_limit: float = 0.0,
                 critics: Mapping[str, Critic] | None = None) -> None: ...
    @property
    def actor_weights(self) -> tuple[tuple[float, ...], ...]: ...
    @property
    def critic_weights(self) -> tuple[float, ...]: ...
    @property
    def critic_errors(self) -> dict[str, float]: ...
    @property
    def critic_mix(self) -> dict[str, float]: ...
    @property
    def errors(self) -> dict[str, float]: ...
    @property
    def choices(self) -> int: ...
    @property
    def fading(self) -> float: ...
    def set_critic_mix(self, weights: Mapping[str, float]) -> None: ...
    def critic_values(self, *, environment: SupportsIndex = 0) -> dict[str, float]: ...
    def select_action(self, inputs: Iterable[_Matrix] | Buffer | None = None, *,
                      available_actions: Iterable[SupportsIndex] | None = None,
                      environment: SupportsIndex = 0) -> ActionDecision: ...
    def policy_probabilities(self, hidden: Iterable[float], *, available_actions: Iterable[SupportsIndex] | None = None,
                             effects: Iterable[Iterable[float]] | None = None) -> tuple[float, ...]: ...
    def decision_features(self, *, environment: SupportsIndex = 0) -> tuple[float, ...]: ...
    def report_reward(self, reward: float, next_inputs: Iterable[_Matrix] | Buffer | None = None, *,
                      terminated: bool = False, truncated: bool = False, environment: SupportsIndex = 0,
                      streams: Mapping[str, float] | None = None, elapsed: float = 1.0) -> float: ...
    def watch(self, inputs: Iterable[_Matrix] | Buffer, *, environment: SupportsIndex = 0) -> None: ...
    def rest(self, *, environment: SupportsIndex = 0) -> None: ...
    def keep_activity(self, share: float, *, environment: SupportsIndex = 0) -> None: ...
    def learn_from(self, errors: float | Mapping[str, float], *, elapsed: float = 1.0, ended: bool = False,
                   environment: SupportsIndex = 0) -> None: ...

class PolicyReport(NamedTuple):
    reward: float
    entropy: float
    miss: float
    held: float

class PolicyTrainer:
    network: MultilayerGLE
    def __init__(self, network: MultilayerGLE, *, dt: float, tau_m: float, tau_r: float, gamma: float = 0.99,
                 lambda_: float = 0.95, entropy: float = 0.01, value_weight: float = 0.5, clip: float | None = None,
                 normalize: bool = True, continuing: bool = False, seed: int = 0, optimizer: _Optimizer = "sgd",
                 momentum: float = 0.0, nesterov: bool = False, betas: tuple[float, float] | None = None,
                 epsilon: float | None = None, weight_decay: float = 0.0,
                 credit: Literal["reverse", "traces"] = "reverse", trace_decay: float | Iterable[float] = 0.9,
                 threads: SupportsIndex | None = None) -> None: ...
    @property
    def actions(self) -> int: ...
    @property
    def steps(self) -> int: ...
    def start(self, observations: _Matrix) -> array[int]: ...
    def step(self, rewards: Iterable[float] | Buffer, observations: _Matrix, terminated: Iterable[bool] | None = None, *,
             elapsed: Iterable[float] | None = None) -> array[int]: ...
    def learn(self, eta: float, *, passes: SupportsIndex = 1) -> PolicyReport: ...

class QuantileCritic:
    trainer: RowTrainer
    actions: int
    quantile_count: int
    def __init__(self, network: MultilayerGLE, *, actions: SupportsIndex = 1, gamma: float = 0.99,
                 outcomes: tuple[float, float] = (0.0, 1.0), slow_rate: float = 0.01, knee: float = 1.0,
                 seed: int = 0, optimizer: _Optimizer = "sgd", momentum: float = 0.0, nesterov: bool = False,
                 betas: tuple[float, float] | None = None, epsilon: float | None = None, weight_decay: float = 0.0,
                 threads: SupportsIndex | None = None) -> None: ...
    @property
    def outcomes(self) -> tuple[float, float]: ...
    @outcomes.setter
    def outcomes(self, outcomes: tuple[float, float]) -> None: ...
    def quantiles(self, observations: _Rows) -> memoryview: ...
    def values(self, observations: _Rows) -> memoryview: ...
    def choose(self, observations: _Rows, *, explore: float = 0.0) -> array[int]: ...
    def learn(self, eta: float, observations: _Rows, taken: Iterable[int], rewards: _Rows, following: _Rows, *,
              ended: Iterable[int] | None = None, elapsed: Iterable[float] | None = None,
              then: Iterable[int] | None = None) -> float: ...

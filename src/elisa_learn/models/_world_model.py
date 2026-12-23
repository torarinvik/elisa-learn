"""A learned model of a world that is seen in part and now and then."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any, NamedTuple, SupportsIndex, TypedDict, Union

from .._credit import LoopTrainer
from .._credit._buffers import MISSING, Workspace, copied, frames_view, zeros
from .._layers import _cpu_backend, _latest_change
from .._network import MultilayerGLE
from ..estimation._estimators import Belief, Estimator
from ..objectives import MixtureLikelihood, NormalLikelihood
from ._buffers import Actions, rows_of

if TYPE_CHECKING:
    from collections.abc import Iterable

    from typing_extensions import Unpack

    from .._types import Dynamics, Floats, LayerModel, LayerRecord, LentRecord, Numbers, Optimizer, StepOptions
    from ._buffers import ActionRows, Taken

    # What a plan does at every step, None where that is not known.
    PlanSteps = Iterable[Union[SupportsIndex, Iterable[float], None]]

_STEP = array("f", [1.0])
_NOTHING = array("f")


class Imagined(NamedTuple):
    """What a WorldModel expects of some plans.

    observations and variances have shape (steps, plans, features); rewards
    and ended, the chance that a step ends the episode, (steps, plans).
    """

    observations: memoryview[float]
    variances: memoryview[float]
    rewards: memoryview[float]
    ended: memoryview[float]


class _WorldShape(TypedDict):
    """What the native code knows of the rows that the network reads and says."""
    features: int
    state: int
    actions: int
    parts: int
    floor: float
    timed: bool


class WorldModel(Estimator):
    """Learn how a world goes on, from what is seen of it and what is done.

    A network reads the observation and the action, with a state of its own
    that it learns to keep, and says what will be observed next and how sure
    that is, the reward, and whether the episode ends. Where a feature is
    missing it goes on from what it expected there, and is told that it was
    not seen. Learning withholds some observations, so that it learns to.

    As an Estimator, predict() takes an action and moves the belief on,
    correct() takes what was then observed, and belief() says what the model
    expects to observe. imagine() follows whole plans without moving it.

    futures above one lets it expect several different outcomes of one step.
    """
    observation_width: int
    state: int
    floor: float
    withhold: float
    timed: bool

    def __init__(self, observation_width: int, *, actions: SupportsIndex | None = None,
                 action_width: SupportsIndex | None = None, state: int = 16, hidden: Iterable[int] = (64,),
                 batch: int = 16, futures: int = 1, floor: float = 1e-3, withhold: float = 0.2, timed: bool = False,
                 dt: float = 1.0, tau_m: float = 1.0, tau_r: float = 1.0, seed: int = 0, optimizer: Optimizer = "adam",
                 **options: Unpack[StepOptions]) -> None:
        self.actions: Actions = Actions(actions, action_width)
        self.observation_width, self.state = int(observation_width), int(state)
        if not 0.0 <= withhold < 1.0 or futures < 1 or self.state < 1 or self.observation_width < 1:
            raise ValueError("WorldModel needs features and a state, futures of at least one, and withhold in [0, 1)")
        features = self.observation_width
        self.floor, self.withhold, self.timed, self._seed = floor, withhold, bool(timed), seed
        self._inputs = self.state + 2 * features + self.actions.width + self.timed
        self._seen = NormalLikelihood(floor=floor) if futures == 1 else MixtureLikelihood(futures, floor=floor)
        self._spread_at = self.state if futures == 1 else self.state + features
        parts, self._spread = (0, 2 * features) if isinstance(self._seen, NormalLikelihood) else (
            self._seen.parts, self._seen.outputs(features))
        self._shares = zeros(parts)
        self._reward_at = self._spread_at + self._spread
        self._outputs = self._reward_at + 2
        self._shape: _WorldShape = {"features": features, "state": self.state, "actions": self.actions.width,
                                    "parts": parts, "floor": floor, "timed": self.timed}
        self.network: MultilayerGLE = MultilayerGLE.from_widths(
            batch, [self._inputs, *hidden, self._outputs], seed=seed)
        self._timing: Dynamics = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}
        # The state comes back as it was, and a missing feature as what was expected of it.
        self._feedback = {place: place for place in range(self.state + features)}
        self._trainer = LoopTrainer(self.network, self._feedback, optimizer=optimizer, **self._timing, **options)
        self._learned, self._kept = 0, Workspace()
        self._acting: LoopTrainer | None = None
        self._latest: Floats | None = None
        self._observed: Floats | None = None
        self._ahead: dict[int, LoopTrainer] = {}
        self._ahead_at = 0
        self.reset()

    # Learning.

    def learn(self, observations: Numbers, actions: ActionRows, *, eta: float, rewards: Numbers | None = None,
              ended: Numbers | None = None, elapsed: Iterable[float] | None = None) -> dict[str, float]:
        """Learn from one block of every row's experience, and return each loss.

        observations have shape (steps + 1, batch, features) and start from
        rest, actions is the steps' actions batch by batch, and rewards and
        ended say what each step brought. A feature that is None or not a
        number was not observed. A row whose episode is over goes on with
        missing observations, rewards and ends, and None for actions.
        """
        batch, features = self.network._layers[0].batch, self.observation_width
        shown = rows_of(observations, features, "observations")
        rows = len(shown) // features - batch
        steps = rows // batch
        if steps < 1 or rows % batch:
            raise ValueError("observations must have a row for every environment, at two steps or more")
        lengths = None if elapsed is None else [float(length) for length in elapsed]
        withheld: LentRecord = {"share": self.withhold, "spared": batch, "seed": self._seed, "lesson": self._learned}
        seen: memoryview[float] = memoryview(shown)  # type: ignore[assignment]  # its values are FP32
        frames = self._frames(self._trainer, seen[:rows * features], self.actions.rows(actions, rows), rows, lengths, withheld)
        rates = self._trainer.forward(frames, elapsed=lengths and [length * self._timing["dt"] for length in lengths])
        given: dict[str, Floats] = {"observation": seen[batch * features:]}
        for name, brought in (("reward", rewards), ("ended", ended)):
            if brought is not None:
                given[name] = rows_of(brought, 1, name)
        targets: LentRecord = {"observations": given["observation"], "rewards": given.get("reward", _NOTHING),
                   "ended": given.get("ended", _NOTHING)}
        found = array("d", bytes(24))
        if not _cpu_backend().world_teach(self._shape, steps, rates.cast("B").cast("f"), targets,
                                          self._trainer.signals, found):
            raise ValueError("the network's outputs are not those of this model")
        losses = {name: loss for name, loss in zip(("observation", "reward", "ended"), found) if name in given}
        for name, loss in losses.items():
            if loss != loss:
                raise ValueError(f"{name} has values that do not fit the rows of the block")
        self._trainer.learn(eta)
        self._learned += 1
        return losses

    def _frames(self, trainer: LoopTrainer, observations: Floats, taken: Taken, rows: int,
                elapsed: Iterable[float] | None = None, withheld: LentRecord | None = None) -> memoryview[float]:
        """The network's inputs: its state, left for it to fill in, what is seen and that it is, and what is done.

        elapsed is how long each step lasts, and withheld which observations are kept from the model.
        """
        frames = trainer.room_for(rows)
        lengths = _STEP if elapsed is None else array("f", elapsed)
        if not _cpu_backend().world_fill(self._shape, observations, taken, lengths,
                                         withheld or {"share": 0.0, "spared": rows, "seed": 0, "lesson": 0}, frames):
            raise ValueError("observations, actions and elapsed must have as many rows as each other")
        return frames

    # Following one world.

    def reset(self) -> None:
        """Start following a world that nothing is known of yet."""
        self._observed, self._latest = None, None
        if self._acting is not None:
            self._acting.network.reset_state()

    def _following(self, rows: int) -> LoopTrainer:
        """A trainer whose network has `rows` rows and the latest weights, to run one block."""
        return LoopTrainer(self.network.with_batch(rows), self._feedback, **self._timing)

    def _actor(self) -> LoopTrainer:
        if self._acting is None:
            self._acting, self._acting_at = self._following(1), self._learned
        elif self._acting_at != self._learned:
            self._refresh(self._acting)
            self._acting_at = self._learned
        return self._acting

    def _standing(self) -> tuple[list[LayerRecord], list[LayerModel], LentRecord]:
        """The layers of the network that follows the world, how they integrate, and what else a native search reads."""
        own = self._actor()
        layers, configured = own.network._cpu_bindings(self._timing["dt"])
        return layers, configured, {"layers": len(layers), "settings": len(configured), "shape": self._shape,
                                    "observed": self._pending(1), "pace": {**self._timing, "threads": own._threads}}

    def _planner(self, rows: int) -> LoopTrainer:
        """A trainer to follow so many plans with, kept for the next ones until some layer is made or set differently."""
        if self._ahead_at != _latest_change[0] or len(self._ahead) > 3:
            self._ahead.clear()
        if rows in self._ahead:
            self._refresh(self._ahead[rows])
        else:
            self._ahead[rows] = self._following(rows)
        self._ahead_at = _latest_change[0]
        return self._ahead[rows]

    def _refresh(self, trainer: LoopTrainer) -> None:
        for own, source in zip(trainer.network._layers, self.network._layers):
            own.weights[:], own.bias[:] = source.weights, source.bias  # type: ignore[assignment]  # arrays of FP32 alike

    def predict(self, action: SupportsIndex | Iterable[float] | None = None, dt: float = 1.0) -> None:
        taken: Any = [action] if self.actions.discrete else (action or [MISSING] * self.actions.width)
        actor = self._actor()
        frame = self._frames(actor, self._pending(1), self.actions.rows(taken, 1), 1, [dt])
        rates = actor.forward(frame, fresh=False, elapsed=[dt * self._timing["dt"]]).cast("B").cast("f")
        self._latest, self._observed = copied(rates), None

    def _pending(self, rows: int) -> array[float]:
        seen = [MISSING] * self.observation_width if self._observed is None else self._observed
        return array("f", seen) * rows

    def correct(self, observation: Numbers | None) -> float:
        """Take in what was observed, or None, and return its log likelihood, or zero before the first predict()."""
        if observation is None:
            return 0.0
        self._observed = rows_of([observation], self.observation_width, "observation")
        if len(self._observed) != self.observation_width:
            raise ValueError("an observation is one row of features")
        if self._latest is None:
            return 0.0
        return _cpu_backend().world_likelihood(self._shape, self._said(self._latest), self._observed)

    def _said(self, row: Iterable[float]) -> Floats:
        """A row of the network's outputs as FP32."""
        return row if isinstance(row, (array, memoryview)) else array("f", row)

    def _expected(self, row: Iterable[float],
                  observed: Floats = _NOTHING) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """The mean and the variance of every feature by a row of outputs, or by what was since observed."""
        means, spreads = (array("d", bytes(8 * self.observation_width)) for _ in range(2))
        _cpu_backend().world_expect(self._shape, self._said(row), observed, means, spreads)
        return tuple(means), tuple(spreads)

    def belief(self) -> Belief:
        """What will be, or was just, observed. A feature that was is certain but for `floor`."""
        return Belief(*self._expected(_NOTHING if self._latest is None else self._latest,
                                      _NOTHING if self._observed is None else self._observed))

    def imagine(self, plans: Iterable[PlanSteps]) -> Imagined:
        """What each plan, a list of actions as long as the others, is expected to lead to from here."""
        listed = [list(plan) for plan in plans]
        rows, steps = len(listed), len(listed[0]) if listed else 0
        if not steps or any(len(plan) != steps for plan in listed):
            raise ValueError("plans must be equally long and have at least one step")
        taken: list[Any] = [plan[step] for step in range(steps) for plan in listed]
        if not self.actions.discrete:
            taken = [value for action in taken for value in (action or [MISSING] * self.actions.width)]
        return self._imagined(self.actions.rows(taken, steps * rows), rows, steps)

    def _imagined(self, taken: Taken, rows: int, steps: int) -> Imagined:
        """What so many plans are expected to lead to, given every plan's first action, then the second."""
        own, trainer = self._actor(), self._planner(rows)
        for layer, source in zip(trainer.network._layers, own.network._layers):
            layer.soma[:], layer.rates[:] = array("f", source.soma) * rows, array("f", source.rates) * rows  # type: ignore  # own arrays alone
        features = self.observation_width
        size = steps * rows
        observed = self._pending(rows) + array("f", [MISSING]) * ((steps - 1) * rows * features)
        rates = trainer.forward(self._frames(trainer, observed, taken, size), fresh=False).cast("B").cast("f")
        means, spreads = zeros(size * features), zeros(size * features)
        rewards, ended = zeros(size), zeros(size)
        if not _cpu_backend().forecast(rates, self._spread_at, self.floor, self._shares,
                                       means, spreads, rewards, ended):
            raise ValueError("forecast rows do not fit this observation head")
        shape = steps, rows
        return Imagined(frames_view(means, (*shape, features)), frames_view(spreads, (*shape, features)),
                        frames_view(rewards, shape), frames_view(ended, shape))

"""A learned model of a world that is seen in part and now and then."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint32, c_uint64
from itertools import chain
from math import isnan
from operator import index
from typing import TYPE_CHECKING, Any, Final, NamedTuple, SupportsIndex, Union

from .._arguments import _finite_fp32, _step_parameters, _thread_count
from .._credit._buffers import MISSING, frames_view, zeros
from .._descent import _descent
from .._handles import Handle
from .._library_calls import fields, lend, quick, whole
from .._library_files import network_like
from .._owned import MOMENTS
from ..estimation._estimators import Belief, Estimator
from ..networks._resident import Resident, finished
from ..objectives import MixtureLikelihood
from ._buffers import Actions, rows_of
from ._world_files import save, settings_of
from .._callers import Closed, sharing

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from typing_extensions import Self

    from .._network import MultilayerGLE
    from .._types import FilePath, Floats, Numbers, Optimizer
    from ._buffers import ActionRows, Taken

    # What a plan does at every step, None where that is not known.
    PlanSteps = Iterable[Union[SupportsIndex, Iterable[float], None]]

# The losses of a block, in the order the library gives them, and the status that says one of them is not a number.
_LOSSES: Final = ("observation", "reward", "ended")
_NOT_A_NUMBER: Final = 2
# The memory holds numbers as doubles, which keep every whole number up to this one.
_LARGEST_SEED: Final = 2**53 - 1
# Where the memory says these, as `WorldCell` in the library.
_TIMED, _FLOOR, _WITHHOLD = 4, 5, 6


class Imagined(NamedTuple):
    """What a WorldModel expects of some plans.

    observations and variances have shape (steps, plans, features); rewards
    and ended, the chance that a step ends the episode, (steps, plans).
    """

    observations: memoryview[float]
    variances: memoryview[float]
    rewards: memoryview[float]
    ended: memoryview[float]


class Followed(NamedTuple):
    """What a WorldModel expected at each step of a recorded stretch before it was shown what came.

    means and variances have shape (steps, features), and likelihoods holds the log likelihood of each observation.
    """

    means: memoryview[float]
    variances: memoryview[float]
    likelihoods: memoryview[float]


class _Shape(Structure):
    """`ElisaLearnWorldShape`."""

    _fields_ = [*fields(c_uint64, "features", "state", "actions", "parts", "seed"),
                *fields(c_double, "floor", "withhold"), ("timed", c_uint32), ("reserved", c_uint32)]


class _Rule(Structure):
    """`ElisaLearnWorldRule`."""

    _fields_ = [*fields(c_double, "dt", "tau_m", "tau_r", "eta", "weight_decay", "momentum", "second_decay", "epsilon"),
                *fields(c_uint32, "nesterov", "adam", "threads", "reserved")]


class WorldModel(Closed, Estimator):
    """Learn how a world goes on, from what is seen of it and what is done.

    A network reads the observation and the action, with a state of its own
    that it learns to keep, and says what will be observed next and how sure
    that is, the reward, and whether the episode ends. Where a feature is
    missing it goes on from what it expected there, and is told that it was
    not seen. Learning withholds some observations, so that it learns to.

    As an Estimator, predict() takes an action and moves the belief on,
    correct() takes what was then observed, and belief() says what the model
    expects to observe. follow() does so through a recorded stretch, and
    imagine() follows whole plans without moving the belief.

    futures above one lets it expect several different outcomes of one step.
    """

    actions: Actions
    observation_width: int
    state: int

    def __init__(self, observation_width: int, *, actions: SupportsIndex | None = None,
                 action_width: SupportsIndex | None = None, state: int = 16, hidden: Iterable[int] = (64,),
                 batch: int = 16, futures: int = 1, floor: float = 1e-3, withhold: float = 0.2, timed: bool = False,
                 dt: float = 1.0, tau_m: float = 1.0, tau_r: float = 1.0, seed: int = 0, optimizer: Optimizer = "adam",
                 momentum: float = 0.0, nesterov: bool = False, betas: tuple[float, float] | None = None,
                 epsilon: float | None = None, weight_decay: float = 0.0, threads: SupportsIndex | None = None) -> None:
        self.actions: Actions = Actions(actions, action_width)
        self.observation_width, self.state = int(observation_width), int(state)
        if not 0.0 <= withhold < 1.0 or futures < 1 or self.state < 1 or self.observation_width < 1:
            raise ValueError("WorldModel needs features and a state, futures of at least one, and withhold in [0, 1)")
        if not 0 <= seed <= _LARGEST_SEED:
            raise ValueError(f"seed must be from 0 to {_LARGEST_SEED}")
        _, dt, tau_m, tau_r, _ = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        momentum, ahead, adam = _descent(optimizer, momentum, nesterov, betas, epsilon, 0)
        rule = _Rule(dt, tau_m, tau_r, 0.0, weight_decay, momentum, adam["second_decay"], adam["epsilon"], ahead,
                     adam["stepping"], _thread_count(threads), 0)
        parts = 0 if futures == 1 else MixtureLikelihood(futures, floor=floor).parts
        shape = _Shape(self.observation_width, self.state, self.actions.width, parts, seed, floor, withhold, bool(timed), 0)
        widths = tuple(map(index, hidden))
        if min((batch, *widths)) < 1:
            raise ValueError("layer dimensions must be positive")
        self._go_on_from(Handle("owned_world", byref(shape), byref(rule), c_uint32(not self.actions.discrete), whole(batch),
                                *lend(array("Q", widths))), rule)

    def _go_on_from(self, world: Handle, rule: _Rule) -> None:
        """Take over what a model of the library's has learned, and where it stands in the world that it follows."""
        counts, cells, memory = world.lent("Qfd")
        self._resident = Resident(network_like(counts, cells), counts[MOMENTS])
        self._hold(memory, rule)

    def _hold(self, memory: Floats, rule: _Rule) -> None:
        """Have the library keep a copy of the memory and the rule."""
        self._record = Handle("world_record", *lend(memory), byref(rule), how="over")
        place, size, ruled, _ = self._record.places(2)
        self._memory, self._rule = self._record.view("d", place, size), _Rule.from_address(ruled)
        self._lend()

    def _lend(self) -> None:
        """Find once what every call hands the library: the memory, the rule and room for one row of each kind."""
        width = self.observation_width
        self._done: Taken = {"choices": array("I", [0] * self.actions.discrete),
                             "vectors": zeros(0 if self.actions.discrete else self.actions.width)}
        self._means, self._variances, self._held = (array("d", bytes(8 * size)) for size in (width, width, 1))
        self._stands, self._runs = lend(self._memory), byref(self._rule)
        self._action = *lend(self._done["choices"]), *lend(self._done["vectors"])
        self._expects, self._likely = (*lend(self._means), *lend(self._variances)), lend(self._held)

    @property
    def network(self) -> MultilayerGLE:
        """The network, which is the model's for good. Load another's weights into it with its load_state_dict()."""
        return self._resident.network

    @property
    def timed(self) -> bool:
        """Whether the network is told how long each step lasted."""
        return bool(self._memory[_TIMED])

    @property
    def floor(self) -> float:
        """The least variance that the model expects of a feature."""
        return self._memory[_FLOOR]

    @floor.setter
    def floor(self, value: float) -> None:
        self._change(value, self.withhold)

    @property
    def withhold(self) -> float:
        """How large a share of the observations lessons hide from the model."""
        return self._memory[_WITHHOLD]

    @withhold.setter
    def withhold(self, value: float) -> None:
        self._change(self.floor, value)

    def _change(self, floor: float, withhold: float) -> None:
        if quick("world_change")(*self._resident.lent(), *self._stands, c_double(floor), c_double(withhold)):
            raise ValueError("floor must be positive and finite, and withhold in [0, 1)")

    def __getstate__(self) -> dict[str, Any]:
        lent = ("_stands", "_runs", "_action", "_expects", "_likely", "_record")
        kept = {name: value for name, value in self.__dict__.items() if name not in lent}
        return {**kept, "_memory": array("d", self._memory), "_rule": bytes(self._rule)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._hold(state["_memory"], _Rule.from_buffer_copy(state["_rule"]))

    def __copy__(self) -> Self:
        """The same learner once more: they share the network and what the library keeps."""
        return sharing(self)

    def save(self, path: FilePath) -> None:
        """Keep the model in a file, its network, its settings and where it stands in the world that it follows included.
        Programs in Elisa and C load it as well."""
        save(self, path)

    @classmethod
    def load(cls, path: FilePath, *, threads: SupportsIndex | None = None) -> Self:
        """The model that `save`, or a program in Elisa or C, wrote. It uses so many threads here, whatever it did there."""
        world = Handle.load("owned_world", path)
        model = cls(**settings_of(world, _Rule()), threads=threads)
        model._go_on_from(world, model._rule)
        return model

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
        if rows < batch or rows % batch:
            raise ValueError("observations must have a row for every environment, at two steps or more")
        taken = self.actions.rows(actions, rows)
        lengths = array("d", () if elapsed is None else elapsed)
        brought = [array("f") if values is None else rows_of(values, 1, name)
                   for name, values in zip(_LOSSES[1:], (rewards, ended))]
        found = array("d", bytes(8 * len(_LOSSES)))
        self._rule.eta = _finite_fp32(eta, "eta")
        status = quick("world_learn")(*self._resident.lent(), *self._stands, self._runs, *lend(shown),
                                      *lend(taken["choices"]), *lend(taken["vectors"]), *lend(lengths), *lend(brought[0]),
                                      *lend(brought[1]), *lend(found))
        losses = {name: loss for name, loss, given in zip(_LOSSES, found, (shown, *brought)) if len(given)}
        if status == _NOT_A_NUMBER:
            wrong = next((name for name, loss in losses.items() if isnan(loss)), None)
            raise ValueError("a lesson takes no infinite numbers" if wrong is None else
                             f"{wrong} has values that do not fit the rows of the block")
        finished(status)
        self._resident.ran()
        return losses

    # Following one world.

    def reset(self) -> None:
        """Start following a world that nothing is known of yet."""
        finished(quick("world_reset")(*self._resident.lent(), *self._stands))

    def predict(self, action: SupportsIndex | Iterable[float] | None = None, dt: float = 1.0) -> None:
        """Move the belief on, by an action that takes `dt` or, where that is None, by one that is not known."""
        if self.actions.discrete:
            choice = 0 if action is None else index(action) + 1  # type: ignore[arg-type]  # a TypeError says what is none
            if not (action is None or 0 < choice <= self.actions.width):
                raise ValueError("actions contains an index outside the model")
            self._done["choices"][0] = choice  # type: ignore[index]  # an array of its own
        else:
            vector = array("f", [MISSING] * self.actions.width if action is None else action)  # type: ignore[arg-type]
            if len(vector) != self.actions.width:
                raise ValueError(f"an action is {self.actions.width} numbers")
            self._done["vectors"][:] = vector  # type: ignore[index]  # an array of its own
        finished(quick("world_predict")(*self._resident.lent(), *self._stands, self._runs, *self._action, c_double(dt)))

    def correct(self, observation: Numbers | None) -> float:
        """Take in what was observed, or None, and return its log likelihood, or zero before the first predict()."""
        if observation is None:
            return 0.0
        seen = rows_of(observation, self.observation_width, "observation")
        if len(seen) != self.observation_width:
            raise ValueError("an observation is one row of features")
        finished(quick("world_correct")(*self._resident.lent(), *self._stands, *lend(seen), *self._likely))
        return self._held[0]

    def belief(self) -> Belief:
        """What will be, or was just, observed. A feature that was is certain but for `floor`."""
        finished(quick("world_belief")(*self._resident.lent(), *self._stands, *self._expects))
        return Belief(tuple(self._means), tuple(self._variances))

    def follow(self, observations: Numbers, actions: ActionRows, *, elapsed: Iterable[float] | None = None) -> Followed:
        """Go on through a recorded stretch: predict() each action and correct() by what was then observed, in one call.

        observations have shape (steps, features), with None or NaN for what was not seen, and actions one for each step.
        """
        width = self.observation_width
        seen = rows_of(observations, width, "observations")
        steps = len(seen) // width
        taken, lengths = self.actions.rows(actions, steps), array("d", () if elapsed is None else elapsed)
        means, variances, held = (array("d", bytes(8 * size)) for size in (len(seen), len(seen), steps))
        finished(quick("world_follow")(*self._resident.lent(), *self._stands, self._runs, *lend(taken["choices"]),
                                       *lend(taken["vectors"]), *lend(lengths), *lend(seen), *lend(means),
                                       *lend(variances), *lend(held)))
        shape = steps, width
        return Followed(memoryview(means).cast("B").cast("d", shape), memoryview(variances).cast("B").cast("d", shape),
                        memoryview(held))

    def imagine(self, plans: Iterable[PlanSteps]) -> Imagined:
        """What each plan, a list of actions as long as the others, is expected to lead to from here."""
        listed = [list(plan) for plan in plans]
        rows = len(listed)
        taken = self._in_turn(listed)
        size, features = rows * len(listed[0]), self.observation_width
        shape = len(listed[0]), rows
        means, variances, rewards, ended = (zeros(length) for length in (size * features, size * features, size, size))
        finished(quick("world_imagine")(*self._resident.lent(), *self._stands, self._runs, whole(rows),
                                        *lend(taken["choices"]), *lend(taken["vectors"]), *lend(means), *lend(variances),
                                        *lend(rewards), *lend(ended)))
        return Imagined(frames_view(means, (*shape, features)), frames_view(variances, (*shape, features)),
                        frames_view(rewards, shape), frames_view(ended, shape))

    def _in_turn(self, plans: Sequence[Sequence[Any]]) -> Taken:
        """The first action of every plan and then the second, as the library reads them."""
        steps = len(plans[0]) if plans else 0
        if not steps or any(len(plan) != steps for plan in plans):
            raise ValueError("plans must be equally long and have at least one step")
        taken = list(chain.from_iterable(zip(*plans)))
        if not self.actions.discrete:
            unknown = [MISSING] * self.actions.width
            taken = [unknown if action is None else action for action in taken]
        return self.actions.rows(taken, steps * len(plans))

"""Policy-gradient learning from whole rollouts, on the CPU or a GPU."""

from __future__ import annotations

from array import array
from ctypes import byref, c_void_p
from itertools import chain
from operator import index
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple

from .._arguments import _finite_fp32
from .._callers import Closed, Uncopied
from .._credit import SignalTrainer
from .._credit._buffers import flat, frames_view, zeros
from .._layers import _cpu_backend, _sequence_buffer
from .._library_binding import explained
from .._library_calls import _NOTHING as _LENT_NOTHING, lend, quick, whole
from .._owned import at_home
from ._rollout_rule import acting, teaching

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import SupportsIndex

    from typing_extensions import Unpack

    from .._network import MultilayerGLE
    from .._types import Floats, Matrix, Numbers, RowOptions, Values
    from ..networks._rollout_learner import Rule
    from ._environment import NativeEnvironment

_NOTHING: Final = array("f")
_NONE_ENDED: Final = array("I")
_FIRST_ROOM = 16
# Among the counts of a record, as `rollout_layout.elisa` lists them: how many frames it has room for, and how many it has.
_COUNT, _ROOM, _FRAMES = 13, 5, 6
_CANCELLED: Final = 5
_SETTING: Final = 11


def _flags(values: Iterable[int]) -> array[int]:
    """What is true among some values, as unsigned integers that are other than 0 there."""
    if type(values) is array and values.typecode == "I":
        return values
    if type(values) in (list, tuple):
        try:
            return array("I", values)
        except (TypeError, OverflowError):
            pass
    return array("I", map(bool, values))


class PolicyReport(NamedTuple):
    """How one PolicyTrainer.learn() went.

    reward is what the environments gave per counted step, entropy how
    undecided the choices were, miss the mean squared error of the guesses of
    reward to come, and held the share of choices that clip held back.
    """

    reward: float
    entropy: float
    miss: float
    held: float


class PolicyTrainer(Uncopied, Closed):
    """Teach a network to act, from rollouts of as many environments as its batch.

    The network's last layer is linear, with one output for each action and
    one more that guesses the reward still to come. start() and step() give
    each environment's next action; learn() then teaches every layer from all
    the steps since start(), by exact credit through time.

    gamma discounts later rewards, and lambda_ from zero to one sets how far
    an action's credit looks past the next guess. entropy rewards undecided
    choices. clip keeps one learn() from changing any choice's probability by
    more than that share, so passes may then go over a rollout more than once.
    With continuing=True an environment goes on with another episode in its row
    after one ends; otherwise the rest of its row teaches nothing.

    The record of a rollout is three arrays this object owns. Elisa fills them
    and learns from them. A network on a GPU runs and learns there.
    """

    _own_copy = "copy.deepcopy"

    network: MultilayerGLE

    def __init__(self, network: MultilayerGLE, *, dt: float, tau_m: float, tau_r: float, gamma: float = 0.99,
                 lambda_: float = 0.95, entropy: float = 0.01, value_weight: float = 0.5, clip: float | None = None,
                 normalize: bool = True, continuing: bool = False, seed: int = 0,
                 **options: Unpack[RowOptions]) -> None:
        self.network = network
        self._trainer = SignalTrainer(network, dt=dt, tau_m=tau_m, tau_r=tau_r, **options)
        self._timing = self._trainer._timing
        layers = network._layers
        self._environments, self._inputs, self._width = layers[0].batch, layers[0].inputs, layers[-1].outputs
        if self._width < 2:
            raise ValueError("the last layer needs an output for each action and one more")
        for name, value in (("gamma", gamma), ("lambda_", lambda_)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        self._aims = (array("f", (gamma, lambda_, _finite_fp32(entropy, "entropy"),
                                  _finite_fp32(value_weight, "value_weight"),
                                  0.0 if clip is None else _finite_fp32(clip, "clip"))),
                      bool(normalize), bool(continuing), seed)
        self._native = network.device == "cpu"
        # The record holds what every layer made of the rollout, and the weights it began with, where they are at hand.
        self._widths = array("Q", (layer.outputs for layer in layers) if self._native else ())
        parameters = sum((layer.inputs + 1) * layer.outputs for layer in layers) if self._native else 0
        self._shape = array("Q", (self._environments, self._inputs, sum(self._widths), self._width, parameters))
        self._acting = acting(self._trainer)
        self._hold(self._made(_FIRST_ROOM))

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        del state["_acting"], state["_lent"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Take over a copy or a pickle, also one from when the network ran by names for its times."""
        self.__dict__.update(state)
        self.__dict__.pop("_pace", None)
        self._acting = acting(self._trainer)
        self._hold(self._record)

    def _hold(self, record: tuple[array[int], array[int], array[float]]) -> None:
        """Keep a record, and how the library's calls take it, with the rule by which the network acts behind it."""
        self._record = record
        self._lent: tuple[Any, ...] = (*chain.from_iterable(map(lend, record)), byref(self._acting))

    @property
    def actions(self) -> int:
        """How many actions there are to choose from."""
        return self._width - 1

    @property
    def steps(self) -> int:
        """How many steps the rollout has so far."""
        return max(self._record[0][_FRAMES] - 1, 0)

    def _made(self, room: int) -> tuple[array[int], array[int], array[float]]:
        """An empty record with room for so many frames."""
        choices, cells = array("Q", (0,)), array("Q", (0,))
        self._checked(_cpu_backend().rollout_sizes(self._shape, room, choices, cells))
        record = (array("Q", bytes(8 * _COUNT)), array("I", bytes(4 * choices[0])), array("f", bytes(4 * cells[0])))
        self._checked(_cpu_backend().rollout_begin(*record, self._shape, room, *self._aims))
        return record

    def _move(self, room: int) -> None:
        """Carry on in a record with room for so many frames."""
        before = self._record
        self._hold(self._made(room))
        self._checked(_cpu_backend().rollout_move(self._widths, *before, *self._record))

    def _checked(self, status: int, reason: str = "observations must match the network") -> None:
        if status == _SETTING and self._native:
            self.network._refused(self._timing["dt"])
        if status:
            raise ValueError(reason)

    def start(self, observations: Matrix) -> array[int]:
        """Begin a rollout from rest with one observation for each environment, and return their first actions."""
        self._checked(_cpu_backend().rollout_finish(*self._record))
        if self._native:
            self.network._block_learner.continues = False
        else:
            self.network.reset_state()
        return self._act("rollout_start", observations)

    def step(self, rewards: Numbers, observations: Matrix, terminated: Iterable[int] | None = None, *,
             elapsed: Iterable[float] | None = None) -> array[int]:
        """Take in what the actions led to, and return each environment's next action.

        terminated marks the environments whose episodes ended with this
        reward. elapsed gives how many discounted steps each reward took.
        """
        counts = self._record[0]
        if not counts[_FRAMES]:
            raise RuntimeError("call start() first")
        rows, given = self._environments, flat(rewards, "rewards")
        ended = _NONE_ENDED if terminated is None else _flags(terminated)
        lengths = _NOTHING if elapsed is None else flat(elapsed, "elapsed")
        if (len(given) != rows or terminated is not None and len(ended) != rows
                or elapsed is not None and len(lengths) != rows):
            raise ValueError("rewards, terminated and elapsed need one value for each environment")
        if counts[_FRAMES] == counts[_ROOM]:
            self._move(2 * counts[_ROOM])
        return self._act("rollout_step", observations, given, lengths, ended)

    def _act(self, call: Literal["rollout_start", "rollout_step"], observations: Matrix,
             *outcome: Values) -> array[int]:
        """Choose for what the environments show now, and record what came of the choices before."""
        if type(observations) is array and observations.typecode == "f":
            seen = observations
        else:
            frames = observations if hasattr(observations, "shape") else [observations]
            seen = _sequence_buffer(frames, self._environments, self._inputs,  # type: ignore[arg-type]  # a whole buffer
                                    "observations")
        if len(seen) != self._environments * self._inputs:
            raise ValueError("observations must be one frame")
        actions = array("I", bytes(4 * self._environments))
        if self._native:
            self._checked(quick(call)(*at_home(self.network).lent(), *self._lent,
                                      *chain.from_iterable(map(lend, outcome)), *lend(seen), *lend(actions)))
        else:
            self._checked(_cpu_backend().rollout_note(*self._record, self._gpu_rates(seen),
                                                      *(outcome or (_NOTHING, _NOTHING, _NONE_ENDED)), seen, actions))
        return actions

    def _decays(self) -> tuple[Any, Any]:
        """What the trainer's traces keep from step to step, or nothing where it gives credit exactly."""
        return lend(self._trainer._trace_decays) if self._trainer._credit == "traces" else _LENT_NOTHING

    def _gpu_rates(self, seen: Floats) -> memoryview[float]:
        shape = 1, self._environments
        silence = frames_view(zeros(self._environments * self._width), (*shape, self._width))
        rates = self.network.run(frames_view(seen, (*shape, self._inputs)), silence, eta=0.0, record_layer=-1,
                                 **self._timing)
        return memoryview(rates).cast("B").cast("f")

    def learn(self, eta: float, *, passes: SupportsIndex = 1) -> PolicyReport:
        """Teach the network from the rollout since start(), which then must be called again."""
        frames = self._record[0][_FRAMES]
        if frames < 2:
            raise RuntimeError("start() and step() a rollout first")
        network, report, passes = self.network, array("d", bytes(32)), int(passes)
        if passes < 1:
            status = _cpu_backend().rollout_finish(*self._record)
        elif self._native:
            rule, owned = teaching(self._trainer, eta)
            status = quick("rollout_learn_by_traces")(*owned.lent(), *self._lent[:-1], byref(rule), *self._decays(),
                                                      whole(passes), *lend(report))
            network._block_learner.continues = False
        else:
            from .._gpu_training._practice import learn_rollout
            status = learn_rollout(network, self._record, self._gpu_rule(eta), passes, report)
        self._checked(status, "the rollout must match the network")
        # Rollouts of one length then leave their rates as a block of that length has them.
        if frames != self._record[0][_ROOM]:
            self._move(frames)
        return PolicyReport(*report)

    def practise(self, environment: NativeEnvironment, rollouts: SupportsIndex, *, steps: SupportsIndex, eta: float,
                 passes: SupportsIndex = 1) -> tuple[PolicyReport, ...]:
        """Act for so many steps and learn from them, again and again, in native code. Returns every rollout's report.

        Each rollout is what start(), as many calls of step() as it has
        steps, and learn() do, while environment answers the actions in
        place of the caller. There are fewer reports where the environment
        ended a rollout.
        """
        rollouts, steps, passes = map(index, (rollouts, steps, passes))
        if min(rollouts, steps, passes) < 1:
            raise ValueError("rollouts, steps and passes must be positive")
        network, reports = self.network, array("d", bytes(32 * rollouts))
        if self._native:
            rule, owned = teaching(self._trainer, eta)
        else:
            rule = self._gpu_rule(eta)
        self._checked(_cpu_backend().rollout_finish(*self._record))
        if self._record[0][_ROOM] != steps + 1:
            self._move(steps + 1)
        completed = array("Q", (0,))
        if self._native:
            status = quick("rollout_practise_by_traces")(
                *owned.lent(), *self._lent[:-1], byref(rule), *self._decays(), c_void_p(environment.address), whole(steps),
                whole(passes), *lend(reports), *lend(completed), None)
            network._block_learner.continues = False
        else:
            from .._gpu_training._practice import practise_rollouts
            status = practise_rollouts(network, self._record, rule, environment.address, steps, passes, reports, completed)
        environment.raise_failure()
        if status not in (0, _CANCELLED):
            self._checked(status, f"the environments must match the network: {explained(status)}")
        return tuple(PolicyReport(*reports[4 * turn:4 * turn + 4]) for turn in range(completed[0]))

    def _gpu_rule(self, eta: float) -> Rule:
        """How the network runs and a step moves its weights on a GPU, which then keeps the moments that the step needs."""
        from .._gpu_training._practice import rollout_rule
        fine, _, momentum, nesterov, adam = self._trainer._pace(eta)
        return rollout_rule(self._timing, fine, self._trainer._weight_decay, momentum, nesterov, adam)

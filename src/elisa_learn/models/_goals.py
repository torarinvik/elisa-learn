"""Getting to a goal: proposing actions, checking them, and making a habit of those that worked."""

from __future__ import annotations

from array import array
from operator import index
from struct import Struct
from typing import TYPE_CHECKING, NamedTuple, SupportsIndex

from .._callers import refuse_own
from .._credit import RowTrainer
from .._credit._buffers import Workspace, copied, frames_view, zeros
from .._layers import _cpu_backend
from ..objectives import ChoiceLikelihood, MixtureLikelihood
from ._buffers import Actions, beside, leading, rows_of
from ._predictive_encoder import PredictiveEncoder

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from .._network import MultilayerGLE
    from .._types import Codes, Floats, LentRecord, Numbers, RowOptions
    from ._buffers import ActionRows

# Why no route was looked for: the library's statuses from 1 on.
_REFUSED = ((ValueError, "a code and a goal are one row each"),
            (RuntimeError, "what the encoder's models say of some code is not a number"),
            (RuntimeError, "a route tries at least one action from at least one code at a time"))
_UNTRIED, _LONGER = 3, 4
# How many steps there is room for at first, and more than any search takes, tries or follows.
_ROOM, _MOST = 64, 0xffffff


class Route(NamedTuple):
    """Actions that should lead to a goal, the codes they should pass through, and how far from it they should end."""

    actions: list[int] | list[tuple[float, ...]]
    codes: list[tuple[float, ...]]
    distance: float


class GoalController:
    """Find actions that lead from one code to another with a PredictiveEncoder.

    Its inverse model proposes the `proposals` actions that most likely lead
    toward the goal from each code reached so far, its forward model says
    where each would lead, and the `width` nearest to the goal are followed
    further.
    """
    encoder: PredictiveEncoder

    def __init__(self, encoder: PredictiveEncoder, *, proposals: int = 3, width: int = 4) -> None:
        instead = "the search runs the encoder's networks themselves, so teach those what it should say"
        refuse_own(encoder, PredictiveEncoder, ("predict", "infer", "propose"), instead)
        if encoder.forward is None or encoder.inverse is None:
            raise ValueError("a GoalController needs an encoder with a forward and an inverse model")
        refuse_own(encoder.forward, RowTrainer, ("rows",), instead)
        refuse_own(encoder.inverse, RowTrainer, ("rows",), instead)
        self.encoder, self._proposals, self._width = encoder, proposals, width

    def route(self, code: Numbers, goal: Numbers, *, steps: int = 1, close: float = 0.0) -> Route:
        """The best route of at most `steps` actions, or the first to end within `close` of the goal."""
        steps = 0 if steps < 1 else min(index(steps), _MOST)
        # Where no step is taken, nothing is tried either.
        proposals, width = (index(self._proposals), index(self._width)) if steps else (1, 1)
        aim: LentRecord = {"steps": steps, "close": close, "proposals": min(max(proposals, 0), _MOST), "width": min(max(width, 0), _MOST)}
        size = self.encoder.width
        given = rows_of(code, size, "a code"), rows_of(goal, size, "a goal")
        found, room = self._found(aim, given, min(steps, _ROOM))
        if found["status"] == _LONGER:
            found, room = self._found(aim, given, found["steps"])
        if found["status"] == _UNTRIED and min(proposals, width) < 0:
            raise OverflowError("proposals and width are not negative")
        if found["status"]:
            kind, reason = _REFUSED[found["status"] - 1]
            raise kind(reason)
        taken, actions = found["steps"], self.encoder.actions
        return Route(room["choices"][:taken].tolist() if actions.discrete else _tuples(room["vectors"], actions.width, taken),
                     _tuples(room["codes"], size, taken), found["distance"])

    def _found(self, aim: LentRecord, given: tuple[Floats, Floats], steps: int) -> tuple[LentRecord, LentRecord]:
        """What the library finds, and where it wrote a route of at most so many steps."""
        encoder, kind = self.encoder, self.encoder.actions
        room: LentRecord = {"choices": array("I", bytes(4 * steps if kind.discrete else 0)),
                "vectors": zeros(0 if kind.discrete else steps * kind.width), "codes": zeros(steps * encoder.width)}
        error, forward, inverse = encoder._action_error, encoder.forward, encoder.inverse
        assert forward is not None and inverse is not None  # as this controller was made with both
        parts = error.parts if isinstance(error, MixtureLikelihood) else 0
        found = _cpu_backend().find_route(
            *forward.network._cpu_bindings(1.0), *inverse.network._cpu_bindings(1.0), encoder.width,
            kind.width, parts, forward._threads, aim, *given, room)
        return found, room


def _tuples(values: Floats, width: int, count: int) -> list[tuple[float, ...]]:
    """The first rows of a flat buffer."""
    return list(Struct(f"={width}f").iter_unpack(memoryview(values)[:count * width]))


class GoalPolicy:
    """A habit: which action to take toward a goal, learned from ways that led to one.

    network reads a code and a goal, each of `width` numbers, and scores the
    actions, or gives MixtureLikelihood(guesses)'s outputs for vectors.
    Every later code on a way that worked is a goal that its actions reached,
    so one long way teaches many short ones.
    """
    actions: Actions
    width: int
    horizon: int
    network: RowTrainer

    def __init__(self, network: MultilayerGLE, width: int, *, actions: SupportsIndex | None = None,
                 action_width: SupportsIndex | None = None, guesses: int = 3, horizon: int = 8,
                 **options: Unpack[RowOptions]) -> None:
        self.actions, self.width, self.horizon = Actions(actions, action_width), width, horizon
        error = ChoiceLikelihood() if self.actions.discrete else MixtureLikelihood(guesses)
        outputs = error.outputs(self.actions.width) if isinstance(error, MixtureLikelihood) else self.actions.width
        self._error = error
        if (network._layers[0].inputs, network._layers[-1].outputs) != (2 * width, outputs):
            raise ValueError(f"the network needs {2 * width} inputs and {outputs} outputs")
        self.network, self._kept = RowTrainer(network, **options), Workspace()

    def practise(self, codes: Numbers, actions: ActionRows, *, eta: float) -> float:
        """Learn from one way, a code before each action and one at the end, and return the loss."""
        way, width = copied(rows_of(codes, self.width, "codes")), self.width
        each = 1 if self.actions.discrete else self.actions.width
        done: Codes | array[float] = array("I", self.actions.encode(actions)) if self.actions.discrete else copied(
            rows_of(actions, each, "actions"))
        count = len(done) // each
        if len(way) != (count + 1) * width:
            raise ValueError("a way has one code more than it has actions")
        # Every code beside each one that it led to at most `horizon` actions later, and what was done there.
        backend, horizon = _cpu_backend(), min(max(self.horizon, 0), count)
        rows = backend.goal_pairs(count, horizon)
        pairs, taken = self._kept.take("pairs", 2 * rows * width), array(done.typecode, bytes(4 * rows * each))
        pair = backend.goal_pair_choices if self.actions.discrete else backend.goal_pair_vectors
        pair(way, width, done, each, horizon, pairs, taken)
        answers = self.network.rows(pairs)
        taken = memoryview(taken)
        wanted = self.actions.inputs(taken, self.actions.known(taken, rows))
        name = "answers" if self.actions.discrete else "targets"
        loss = self._error.add(frames_view(answers, (rows, self.network._outputs)), self.network.signals,
                               **{name: wanted})
        self.network.learn(eta)
        return loss

    def choose(self, code: Numbers, goal: Numbers) -> int | tuple[float, ...]:
        """The action that most likely leads from a code toward a goal."""
        answers = self.network.rows(beside(self._kept, "pairs", (rows_of(code, self.width, "a code"), self.width),
                                           (rows_of(goal, self.width, "a goal"), self.width)))
        return leading(self.actions, self._error, answers, 1)[0][0]

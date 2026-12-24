"""Getting to a goal: proposing actions, checking them, and making a habit of those that worked."""

from __future__ import annotations

from array import array
from ctypes import CFUNCTYPE, Structure, byref, c_double, c_int32, c_uint32, c_uint64, c_void_p, memmove
from functools import partial
from operator import index
from struct import Struct
from typing import TYPE_CHECKING, Any, NamedTuple, SupportsIndex

from .._callers import own_methods
from .._credit import RowTrainer
from .._credit._buffers import Workspace, copied, frames_view, zeros
from .._layers import _cpu_backend
from .._library_calls import fields, lend, quick
from .._listener import Listener
from .._owned import at_home
from ..objectives import ChoiceLikelihood, MixtureLikelihood
from ._buffers import Actions, beside, leading, rows_of
from ._planning import copy_of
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
_UNTRIED, _LONGER, _GIVEN_UP = 3, 4, 5
# The same reasons, as the C interface numbers them.
_AS_NUMBERED = {0: 0, 1: 1, 2: 2, 5: _GIVEN_UP, 11: _UNTRIED, 23: _LONGER}
# How many steps there is room for at first, and more than any search takes, tries or follows.
_ROOM, _MOST = 64, 0xffffff


class Route(NamedTuple):
    """Actions that should lead to a goal, the codes they should pass through, and how far from it they should end."""

    actions: list[int] | list[tuple[float, ...]]
    codes: list[tuple[float, ...]]
    distance: float


# What the library calls: how many codes or actions, the codes, and where to read and write the rest.
_PROPOSE = CFUNCTYPE(c_int32, c_void_p, c_uint64, c_void_p, c_void_p, c_uint64, c_void_p, c_void_p, c_void_p)
_FORESEE = CFUNCTYPE(c_int32, c_void_p, c_uint64, c_void_p, c_void_p, c_void_p, c_void_p)


class _Aim(Structure):
    """`ElisaLearnGoalAim`."""

    _fields_ = [*fields(c_uint64, "actions", "parts", "steps", "proposals", "width"), ("close", c_double), ("threads", c_uint32)]


class _Callbacks(Structure):
    """`ElisaLearnRouteGuide`."""

    _fields_ = [("context", c_void_p), ("propose", _PROPOSE), ("foresee", _FORESEE)]


class GoalController:
    """Find actions that lead from one code to another with a PredictiveEncoder.

    Its inverse model proposes the `proposals` actions that most likely lead
    toward the goal from each code reached so far, its forward model says
    where each would lead, and the `width` nearest to the goal are followed
    further. The library runs both. An encoder whose propose() or predict()
    is your own is asked instead, once for all codes of a step.
    """
    encoder: PredictiveEncoder

    def __init__(self, encoder: PredictiveEncoder, *, proposals: int = 3, width: int = 4) -> None:
        if not isinstance(encoder, PredictiveEncoder):
            raise TypeError(f"expected a PredictiveEncoder, not a {type(encoder).__name__}")
        if encoder.forward is None or encoder.inverse is None:
            raise ValueError("a GoalController needs an encoder with a forward and an inverse model")
        self.encoder, self._proposals, self._width = encoder, proposals, width
        self._asked()

    def _asked(self) -> tuple[bool, bool]:
        """Whether the caller's own methods say where actions lead, and which to try."""
        encoder = self.encoder
        proposing = bool(own_methods(encoder, PredictiveEncoder, ("propose",)) or own_methods(encoder.inverse, RowTrainer, ("rows",)))
        if not proposing and own_methods(encoder, PredictiveEncoder, ("infer",)):
            raise TypeError("a route goes by the encoder's propose(), which does not ask infer(): override propose() too")
        return bool(own_methods(encoder, PredictiveEncoder, ("predict",)) or own_methods(encoder.forward, RowTrainer, ("rows",))), proposing

    def route(self, code: Numbers, goal: Numbers, *, steps: int = 1, close: float = 0.0) -> Route:
        """The best route of at most `steps` actions, or the first to end within `close` of the goal."""
        steps = 0 if steps < 1 else min(index(steps), _MOST)
        # Where no step is taken, nothing is tried either.
        proposals, width = (index(self._proposals), index(self._width)) if steps else (1, 1)
        aim: LentRecord = {"steps": steps, "close": close, "proposals": min(max(proposals, 0), _MOST), "width": min(max(width, 0), _MOST)}
        size = self.encoder.width
        given = rows_of(code, size, "a code"), rows_of(goal, size, "a goal")
        look = partial(self._guided, asked) if any(asked := self._asked()) else self._found
        found, room = look(aim, given, min(steps, _ROOM))
        while found["status"] == _LONGER:
            found, room = look(aim, given, found["steps"])
        if found["status"] == _UNTRIED and min(proposals, width) < 0:
            raise OverflowError("proposals and width are not negative")
        if found["status"]:
            kind, reason = _REFUSED[found["status"] - 1]
            raise kind(reason)
        taken, actions = found["steps"], self.encoder.actions
        return Route(room["choices"][:taken].tolist() if actions.discrete else _tuples(room["vectors"], actions.width, taken),
                     _tuples(room["codes"], size, taken), found["distance"])

    def _room(self, steps: int) -> LentRecord:
        """Room for a route of so many steps."""
        kind = self.encoder.actions
        return {"choices": array("I", bytes(4 * steps if kind.discrete else 0)),
                "vectors": zeros(0 if kind.discrete else steps * kind.width), "codes": zeros(steps * self.encoder.width)}

    def _guided(self, asked: tuple[bool, bool], aim: LentRecord, given: tuple[Floats, Floats], steps: int) -> tuple[LentRecord, LentRecord]:
        """The same as _found() where the encoder's own methods answer for one of its models, or for both."""
        encoder, room, guide = self.encoder, self._room(steps), _Guide(self.encoder)
        assert encoder.forward is not None and encoder.inverse is not None  # as this controller was made with both
        parts = 0 if encoder.actions.discrete else aim["proposals"] if asked[1] else encoder._action_error.parts  # type: ignore[union-attr]
        settings = _Aim(encoder.actions.width, parts, aim["steps"], aim["proposals"], aim["width"], aim["close"], encoder.forward._threads)
        taken, distance = c_uint64(), c_double()
        status = quick("goal_route_guided")(
            *_network(encoder.forward, asked[0]), *_network(encoder.inverse, asked[1]), byref(settings), *lend(given[0]), *lend(given[1]), byref(guide.callbacks), guide.listener.lent(),
            *lend(room["choices"]), *lend(room["vectors"]), *lend(room["codes"]), byref(taken), byref(distance))
        guide.listener.raise_failure()
        return {"status": _AS_NUMBERED[status], "steps": taken.value, "distance": distance.value}, room

    def _found(self, aim: LentRecord, given: tuple[Floats, Floats], steps: int) -> tuple[LentRecord, LentRecord]:
        """What the library finds, and where it wrote a route of at most so many steps."""
        encoder, kind, room = self.encoder, self.encoder.actions, self._room(steps)
        error, forward, inverse = encoder._action_error, encoder.forward, encoder.inverse
        assert forward is not None and inverse is not None  # as this controller was made with both
        parts = error.parts if isinstance(error, MixtureLikelihood) else 0
        found = _cpu_backend().find_route(
            *forward.network._cpu_bindings(1.0), *inverse.network._cpu_bindings(1.0), encoder.width,
            kind.width, parts, forward._threads, aim, *given, room)
        return found, room


def _network(model: RowTrainer, own: bool) -> tuple[Any, ...]:
    """A model's network as the library takes it, or none where the caller answers for it."""
    if own:
        return *lend(array("Q")), *lend(array("f"))
    lent = at_home(model.network).arrays()
    return *lend(lent._counts), *lend(lent._cells)


class _Guide:
    """What the library asks of an encoder with methods of its own. What one of them raises ends the search."""

    def __init__(self, encoder: PredictiveEncoder) -> None:
        self._encoder, self.listener = encoder, Listener()
        self.callbacks = _Callbacks(None, _PROPOSE(self.listener.heeding(self._propose)), _FORESEE(self.listener.heeding(self._foresee)))

    def _propose(self, rows: int, codes: int, goal: int, each: int, choices: int | None, vectors: int | None, counts: int) -> None:
        """Write what the encoder would try from each code where the library has room for it."""
        encoder, kind = self._encoder, self._encoder.actions
        proposed: list[Any] = list(encoder.propose(copy_of("f", codes, rows * encoder.width), copy_of("f", goal, encoder.width) * rows, each))
        if len(proposed) != rows or any(len(actions) > each for actions in proposed):
            raise ValueError(f"propose must return a list of at most {each} actions for each of {rows} codes")
        told = array("I", map(len, proposed))
        memmove(counts, told.tobytes(), 4 * rows)
        blank = 0 if kind.discrete else (0.0,) * kind.width
        flat = [action for actions in proposed for action in (*actions, *[blank] * (each - len(actions)))]
        if kind.discrete:
            assert choices is not None  # there is room for choices where actions are choices
            kind.encode(flat)
            memmove(choices, array("I", flat).tobytes(), 4 * rows * each)
        else:
            assert vectors is not None  # and for vectors where they are not
            numbers = rows_of(flat, kind.width, "proposed actions")
            if len(numbers) != rows * each * kind.width:
                raise ValueError(f"proposed actions must be rows of {kind.width} numbers")
            memmove(vectors, copied(numbers).tobytes(), 4 * rows * each * kind.width)

    def _foresee(self, rows: int, codes: int, choices: int | None, vectors: int | None, later: int) -> None:
        """Write where the encoder says that each action leads."""
        encoder = self._encoder
        actions = copy_of("I", choices, rows) if choices is not None else copy_of("f", vectors, rows * encoder.actions.width)
        led = rows_of(encoder.predict(copy_of("f", codes, rows * encoder.width), actions), encoder.width, "predicted codes")
        if len(led) != rows * encoder.width:
            raise ValueError(f"predict must return {rows} rows of {encoder.width} numbers")
        memmove(later, copied(led).tobytes(), 4 * len(led))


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

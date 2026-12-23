"""Getting to a goal: proposing actions, checking them, and making a habit of those that worked."""

from __future__ import annotations

from array import array
from operator import index
from struct import Struct
from typing import NamedTuple

from .._credit import RowTrainer
from .._credit._buffers import Workspace, copied, frames_view, zeros
from .._layers import _cpu_backend
from ..objectives import ChoiceLikelihood, MixtureLikelihood
from ._buffers import Actions, beside, leading, rows_of

# Why no route was looked for.
_REFUSED = ("a code and a goal are one row each",
            "what the encoder's models say of some code is not a number",
            "a route tries at least one action from at least one code at a time")


class Route(NamedTuple):
    """Actions that should lead to a goal, the codes they should pass through, and how far from it they should end."""

    actions: list
    codes: list
    distance: float


class GoalController:
    """Find actions that lead from one code to another with a PredictiveEncoder.

    Its inverse model proposes the `proposals` actions that most likely lead
    toward the goal from each code reached so far, its forward model says
    where each would lead, and the `width` nearest to the goal are followed
    further.
    """

    def __init__(self, encoder, *, proposals=3, width=4):
        if encoder.forward is None or encoder.inverse is None:
            raise ValueError("a GoalController needs an encoder with a forward and an inverse model")
        self.encoder, self._proposals, self._width = encoder, proposals, width

    def route(self, code, goal, *, steps=1, close=0.0) -> Route:
        """The best route of at most `steps` actions, or the first to end within `close` of the goal."""
        encoder, kind, steps = self.encoder, self.encoder.actions, max(index(steps), 0)
        size, parts = encoder.width, 0 if kind.discrete else encoder._action_error.parts
        room = {"choices": array("I", bytes(4 * steps if kind.discrete else 0)),
                "vectors": zeros(0 if kind.discrete else steps * kind.width), "codes": zeros(steps * size)}
        aim = {"steps": steps, "close": close, "proposals": max(self._proposals, 0), "width": max(self._width, 0)}
        found = _cpu_backend().find_route(
            *encoder.forward.network._cpu_bindings(1.0), *encoder.inverse.network._cpu_bindings(1.0), size, kind.width,
            parts, encoder.forward._threads, aim, rows_of(code, size, "a code"), rows_of(goal, size, "a goal"), room)
        if found["status"]:
            raise ValueError(_REFUSED[found["status"] - 1])
        taken, codes = found["steps"], room["codes"]
        actions = room["choices"][:taken].tolist() if kind.discrete else _tuples(room["vectors"], kind.width, taken)
        return Route(actions, _tuples(codes, size, taken), found["distance"])


def _tuples(values, width, count):
    """The first rows of a flat buffer."""
    return list(Struct(f"={width}f").iter_unpack(memoryview(values)[:count * width]))


class GoalPolicy:
    """A habit: which action to take toward a goal, learned from ways that led to one.

    network reads a code and a goal, each of `width` numbers, and scores the
    actions, or gives MixtureLikelihood(guesses)'s outputs for vectors.
    Every later code on a way that worked is a goal that its actions reached,
    so one long way teaches many short ones.
    """

    def __init__(self, network, width, *, actions=None, action_width=None, guesses=3, horizon=8, **options):
        self.actions, self.width, self.horizon = Actions(actions, action_width), width, horizon
        self._error = ChoiceLikelihood() if self.actions.discrete else MixtureLikelihood(guesses)
        outputs = self.actions.width if self.actions.discrete else self._error.outputs(self.actions.width)
        if (network._layers[0].inputs, network._layers[-1].outputs) != (2 * width, outputs):
            raise ValueError(f"the network needs {2 * width} inputs and {outputs} outputs")
        self.network, self._kept = RowTrainer(network, **options), Workspace()

    def practise(self, codes, actions, *, eta) -> float:
        """Learn from one way, a code before each action and one at the end, and return the loss."""
        codes, width = copied(rows_of(codes, self.width, "codes")), self.width
        each = 1 if self.actions.discrete else self.actions.width
        done = array("I", self.actions.encode(actions)) if self.actions.discrete else copied(
            rows_of(actions, each, "actions"))
        count = len(done) // each
        if len(codes) != (count + 1) * width:
            raise ValueError("a way has one code more than it has actions")
        # Every code beside each one that it led to at most `horizon` actions later, and what was done there.
        backend, horizon = _cpu_backend(), min(max(self.horizon, 0), count)
        rows = backend.goal_pairs(count, horizon)
        pairs, taken = self._kept.take("pairs", 2 * rows * width), array(done.typecode, bytes(4 * rows * each))
        pair = backend.goal_pair_choices if self.actions.discrete else backend.goal_pair_vectors
        pair(codes, width, done, each, horizon, pairs, taken)
        answers = self.network.rows(pairs)
        taken = memoryview(taken)
        wanted = self.actions.inputs(taken, self.actions.known(taken, rows))
        name = "answers" if self.actions.discrete else "targets"
        loss = self._error.add(frames_view(answers, (rows, self.network._outputs)), self.network.signals,
                               **{name: wanted})
        self.network.learn(eta)
        return loss

    def choose(self, code, goal):
        """The action that most likely leads from a code toward a goal."""
        answers = self.network.rows(beside(self._kept, "pairs", (rows_of(code, self.width, "a code"), self.width),
                                           (rows_of(goal, self.width, "a goal"), self.width)))
        return leading(self.actions, self._error, answers, 1)[0][0]

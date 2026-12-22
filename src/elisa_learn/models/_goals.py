"""Getting to a goal: proposing actions, checking them, and making a habit of those that worked."""

from __future__ import annotations

from array import array
from typing import NamedTuple

from .._credit import RowTrainer
from .._credit._buffers import Workspace, copied, frames_view
from .._layers import _cpu_backend
from .._planning._search import _BranchSearch
from ..objectives import ChoiceLikelihood, MixtureLikelihood
from ._buffers import Actions, beside, leading, rows_of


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
        size = self.encoder.width
        code, goal = (tuple(rows_of(values, size, "a code")) for values in (code, goal))
        near = _distances(array("f", code), array("f", goal))[0]
        if near <= close or steps < 1:
            return Route([], [], near)
        search = _BranchSearch(queueing=False, width=self._width, horizon=steps,
                               budget=steps * self._width * self._proposals)
        # What was done to reach each code so far, by its number in the search.
        tried, best, following = [(None, None, code)], 0, [0]
        while following:
            branches = self._continued(tried, following, goal)
            parents = [parent for parent, _ in branches]
            led = self.encoder.predict(_codes(tried, parents), self._flat([action for _, action in branches]))
            far = _distances(led, array("f", goal))
            for place, (parent, action) in enumerate(branches):
                tried.append((parent, action, tuple(led[place * size:(place + 1) * size])))
            following = search.offer(parents, [-distance for distance in far],
                                     [distance <= close for distance in far], ())
            reached = far[search.best - len(tried)]
            if reached < near:
                near, best = reached, search.best
        return _retraced(tried, best, near)

    def _continued(self, tried, following, goal):
        """The most likely actions toward the goal from each of the codes that are followed, beside its number."""
        proposed = self.encoder.propose(_codes(tried, following), array("f", goal) * len(following), self._proposals)
        return [(number, action) for number, actions in zip(following, proposed) for action in actions]

    def _flat(self, actions):
        return actions if self.encoder.actions.discrete else [value for action in actions for value in action]


def _codes(tried, numbers):
    """The codes reached so far that have these numbers, one after the other."""
    return array("f", [value for number in numbers for value in tried[number][2]])


def _retraced(tried, number, distance):
    """The route to a code, from the start on."""
    actions, codes = [], []
    while number:
        number, action, code = tried[number]
        actions.append(action)
        codes.append(code)
    return Route(actions[::-1], codes[::-1], distance)


def _distances(codes, goal):
    """How far each row of codes is from the goal."""
    found = array("d", bytes(8 * (len(codes) // len(goal))))
    if not _cpu_backend().goal_distances(codes, goal, found):
        raise ValueError("codes and goals must be equally wide")
    return found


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

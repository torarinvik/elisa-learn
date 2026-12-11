"""Getting to a goal: proposing actions, checking them, and making a habit of those that worked."""

from __future__ import annotations

from array import array
from typing import NamedTuple

from .._credit import RowTrainer
from .._credit._buffers import Workspace, copied, frames_view
from ..objectives import ChoiceLikelihood, MixtureLikelihood, probabilities
from ._buffers import Actions, beside, rows_of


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
        best = Route([], [], _distance(code, goal))
        reached = [(best.distance, code, best)]
        for _ in range(steps):
            if best.distance <= close:
                break
            tried = []
            proposed = self.encoder.infer([value for _, own, _ in reached for value in own], list(goal) * len(reached))
            for (_, own, route), answers in zip(reached, proposed):
                tried.extend((own, route, action) for action in self._likely(answers))
            actions = [action for _, _, action in tried]
            if not self.encoder.actions.discrete:
                actions = [value for action in actions for value in action]
            led = self.encoder.predict([value for own, _, _ in tried for value in own], actions)
            reached = []
            for place, (_, route, action) in enumerate(tried):
                after = tuple(led[place * size:(place + 1) * size])
                far = _distance(after, goal)
                reached.append((far, after, Route([*route.actions, action], [*route.codes, after], far)))
            reached = sorted(reached, key=lambda way: way[0])[:self._width]
            if reached[0][0] < best.distance:
                best = reached[0][2]
        return best

    def _likely(self, answers):
        if self.encoder.actions.discrete:
            ranked = sorted(range(len(answers)), key=lambda action: -answers[action])
            return ranked[:self._proposals]
        return [vector for _, vector, _ in answers[:self._proposals]]


def _distance(left, right):
    return sum((a - b) ** 2 for a, b in zip(left, right)) ** 0.5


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
        # Every code, what was done there, and each one that it led to so many actions later.
        own, goals, taken = array("f"), array("f"), array(done.typecode)
        for later in range(1, min(self.horizon, count) + 1):
            own.extend(codes[:(count + 1 - later) * width])
            goals.extend(codes[later * width:])
            taken.extend(done[:(count + 1 - later) * each])
        rows = len(own) // width
        answers = self.network.rows(beside(self._kept, "pairs", (own, width), (goals, width)))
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
        if self.actions.discrete:
            chances = probabilities(answers)
            return max(range(len(chances)), key=chances.__getitem__)
        return self._error.read(answers)[0][1]

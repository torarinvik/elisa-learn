"""A learned model of a world that is seen in part and now and then."""

from __future__ import annotations

from array import array
from math import exp, log, pi
from typing import NamedTuple

from .._credit import LoopTrainer
from .._credit._buffers import MISSING, Workspace, copied, frames_view
from .._layers import _cpu_backend
from .._network import MultilayerGLE
from ..estimation._estimators import Belief, Estimator
from ..objectives import MixtureLikelihood, NormalLikelihood, SquaredError, YesNoLikelihood, variances
from ._buffers import Actions, columns, rows_of


class Imagined(NamedTuple):
    """What a WorldModel expects of some plans.

    observations and variances have shape (steps, plans, features); rewards
    and ended, the chance that a step ends the episode, (steps, plans).
    """

    observations: memoryview
    variances: memoryview
    rewards: memoryview
    ended: memoryview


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

    def __init__(self, observation_width, *, actions=None, action_width=None, state=16, hidden=(64,), batch=16,
                 futures=1, floor=1e-3, withhold=0.2, timed=False, dt=1.0, tau_m=1.0, tau_r=1.0, seed=0,
                 optimizer="adam", **options):
        self.actions = Actions(actions, action_width)
        self.observation_width, self.state = int(observation_width), int(state)
        if not 0.0 <= withhold < 1.0 or futures < 1 or self.state < 1 or self.observation_width < 1:
            raise ValueError("WorldModel needs features and a state, futures of at least one, and withhold in [0, 1)")
        features = self.observation_width
        self.floor, self.withhold, self.timed, self._seed = floor, withhold, bool(timed), seed
        self._inputs = self.state + 2 * features + self.actions.width + self.timed
        self._error = SquaredError()
        if futures == 1:
            self._seen, self._spread_at, self._spread = NormalLikelihood(floor=floor), self.state, 2 * features
        else:
            self._seen, self._spread_at = MixtureLikelihood(futures, floor=floor), self.state + features
            self._spread = self._seen.outputs(features)
        self._reward_at = self._spread_at + self._spread
        self._outputs = self._reward_at + 2
        self.network = MultilayerGLE.from_widths(batch, [self._inputs, *hidden, self._outputs], seed=seed)
        self._timing = dict(dt=dt, tau_m=tau_m, tau_r=tau_r)
        # The state comes back as it was, and a missing feature as what was expected of it.
        self._feedback = {place: place for place in range(self.state + features)}
        self._trainer = LoopTrainer(self.network, self._feedback, optimizer=optimizer, **self._timing, **options)
        self._learned, self._kept = 0, Workspace()
        self._acting = self._latest = None
        self.reset()

    # Learning.

    def learn(self, observations, actions, *, eta, rewards=None, ended=None, elapsed=None) -> dict:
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
        read = self._kept.take("read", rows * features)
        read[:] = memoryview(shown)[:rows * features]
        _cpu_backend().withhold_rows(read, features, batch, self.withhold, self._seed, self._learned)
        lengths = None if elapsed is None else [float(length) for length in elapsed]
        rates = self._trainer.forward(self._frames(self._trainer, read, actions, rows, lengths), elapsed=lengths and [
            length * self._timing["dt"] for length in lengths]).cast("B").cast("f")
        targets, losses = memoryview(shown)[batch * features:], {}
        losses["observation"] = self._teach(self._seen, rates, self._spread_at, self._spread, steps, targets)
        if self._spread_at != self.state:
            self._teach(self._error, rates, self.state, features, steps, targets)
        for name, objective, place, given in (("reward", self._error, 0, rewards),
                                              ("ended", YesNoLikelihood(), 1, ended)):
            if given is not None:
                losses[name] = self._teach(objective, rates, self._reward_at + place, 1, steps,
                                           rows_of(given, 1, name))
        self._trainer.learn(eta)
        self._learned += 1
        return losses

    def _teach(self, objective, rates, first, width, steps, targets):
        size = len(rates) // self._outputs * width
        guess = columns(rates, self._outputs, first, width, self._kept.take("guess", size))
        asked = self._kept.take("asked", size)
        _cpu_backend().fill_values(asked, 0.0)
        objective.weight = 1.0 / steps
        loss = objective.add(frames_view(guess, (len(guess) // width, width)), asked, targets=targets)
        _cpu_backend().add_columns(asked, width, self._trainer.signals, self._outputs, first)
        return loss

    def _frames(self, trainer, observations, actions, rows, elapsed=None):
        """The network's inputs: its state, left for it to fill in, what is seen and that it is, and what is done.

        elapsed is how long each step lasts.
        """
        backend, features, known = _cpu_backend(), self.observation_width, self.actions.known(actions, rows)
        frames, seen = trainer.room_for(rows), self._kept.take("seen", len(observations))
        backend.fill_values(frames, MISSING)
        backend.mark_present(observations, seen)
        parts = [(observations, features), (seen, features), (self.actions.inputs(actions, known), self.actions.width)]
        if self.timed:
            lengths, each = array("f"), rows // len(elapsed or [1.0])
            for length in elapsed or [1.0]:
                lengths.extend(array("f", [length]) * each)
            parts.append((lengths, 1))
        first = self.state
        for values, width in parts:
            if not backend.put_columns(values, width, frames, self._inputs, first):
                raise ValueError("observations, actions and elapsed must have as many rows as each other")
            first += width
        return frames

    # Following one world.

    def reset(self) -> None:
        """Start following a world that nothing is known of yet."""
        self._observed, self._latest = None, None
        if self._acting is not None:
            self._acting.network.reset_state()

    def _following(self, rows):
        """A trainer whose network has `rows` rows and the latest weights, to run one block."""
        trainer = LoopTrainer(self.network.with_batch(rows), self._feedback, **self._timing)
        return trainer

    def _actor(self):
        if self._acting is None:
            self._acting, self._acting_at = self._following(1), self._learned
        elif self._acting_at != self._learned:
            for own, source in zip(self._acting.network._layers, self.network._layers):
                own.weights[:], own.bias[:] = source.weights, source.bias
            self._acting_at = self._learned
        return self._acting

    def predict(self, action=None, dt: float = 1.0) -> None:
        taken = [action] if self.actions.discrete else (action or [MISSING] * self.actions.width)
        actor = self._actor()
        frame = self._frames(actor, self._pending(1), taken, 1, [dt])
        rates = actor.forward(frame, fresh=False, elapsed=[dt * self._timing["dt"]]).cast("B").cast("f")
        self._latest, self._observed = copied(rates), None

    def _pending(self, rows):
        seen = [MISSING] * self.observation_width if self._observed is None else self._observed
        return array("f", seen) * rows

    def correct(self, observation) -> float:
        """Take in what was observed, or None, and return its log likelihood, or zero before the first predict()."""
        if observation is None:
            return 0.0
        self._observed = rows_of([observation], self.observation_width, "observation")
        if len(self._observed) != self.observation_width:
            raise ValueError("an observation is one row of features")
        if self._latest is None:
            return 0.0
        seen = [value == value for value in self._observed]
        if not any(seen):
            return 0.0
        guesses = self._guesses(self._latest)
        chances = [log(max(share, 1e-30)) + sum(
            -0.5 * ((value - mean) ** 2 / spread + log(2 * pi * spread))
            for value, mean, spread, known in zip(self._observed, means, spreads, seen) if known)
            for share, means, spreads in guesses]
        best = max(chances)
        return best + log(sum(exp(chance - best) for chance in chances))

    def _guesses(self, row):
        """The outcomes a row of outputs stands for, as (probability, means, variances)."""
        part = row[self._spread_at:self._reward_at]
        if isinstance(self._seen, MixtureLikelihood):
            return self._seen.read(part)
        features = self.observation_width
        return [(1.0, tuple(part[:features]), tuple(variances(part[features:], self.floor)))]

    def _expected(self, row):
        guesses = self._guesses(row)
        mean = tuple(sum(share * means[place] for share, means, _ in guesses)
                     for place in range(self.observation_width))
        return mean, tuple(sum(share * (spreads[place] + (means[place] - mean[place]) ** 2)
                               for share, means, spreads in guesses) for place in range(self.observation_width))

    def belief(self) -> Belief:
        """What will be, or was just, observed. A feature that was is certain but for `floor`."""
        if self._latest is None:
            unknown = (0.0,) * self.observation_width, (float("inf"),) * self.observation_width
        else:
            unknown = self._expected(self._latest)
        if self._observed is None:
            return Belief(*unknown)
        seen = [(value, self.floor) if value == value else own for value, *own in zip(self._observed, *unknown)]
        return Belief(*(tuple(part) for part in zip(*seen)))

    def imagine(self, plans) -> Imagined:
        """What each plan, a list of actions as long as the others, is expected to lead to from here."""
        plans = [list(plan) for plan in plans]
        rows, steps = len(plans), len(plans[0]) if plans else 0
        if not steps or any(len(plan) != steps for plan in plans):
            raise ValueError("plans must be equally long and have at least one step")
        own, trainer = self._actor(), self._following(rows)
        for layer, source in zip(trainer.network._layers, own.network._layers):
            layer.soma[:], layer.rates[:] = source.soma * rows, source.rates * rows
        taken = [plan[step] for step in range(steps) for plan in plans]
        observed = self._pending(rows) + array("f", [MISSING]) * ((steps - 1) * rows * self.observation_width)
        frames = self._frames(trainer, observed, taken, steps * rows)
        rates = trainer.forward(frames, fresh=False).cast("B").cast("f")
        features, means, spreads = self.observation_width, array("f"), array("f")
        if isinstance(self._seen, MixtureLikelihood):
            for row in range(steps * rows):
                mean, variance = self._expected(rates[row * self._outputs:(row + 1) * self._outputs])
                means.extend(mean)
                spreads.extend(variance)
        else:
            means = columns(rates, self._outputs, self.state, features)
            spreads = variances(columns(rates, self._outputs, self.state + features, features), self.floor)
        rewards = columns(rates, self._outputs, self._reward_at, 1)
        ended = columns(rates, self._outputs, self._reward_at + 1, 1)
        _cpu_backend().yes_chances(array("f", ended), ended)
        shape = steps, rows
        return Imagined(frames_view(means, (*shape, features)), frames_view(spreads, (*shape, features)),
                        frames_view(rewards, shape), frames_view(ended, shape))

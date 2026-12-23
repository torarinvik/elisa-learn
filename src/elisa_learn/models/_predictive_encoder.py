"""An encoder that learns what matters from what happens next and from what was done."""

from __future__ import annotations

from .._credit import RowTrainer, SignalTrainer, SlowCopy
from .._credit._buffers import Workspace, frames_view
from .._layers import _cpu_backend
from ..objectives import ChoiceLikelihood, MixtureLikelihood, SquaredError, probabilities
from ._buffers import Actions, beside, leading, rows_of


class PredictiveEncoder:
    """Learn codes of observations from which the next code, or the action between two, can be told.

    encoder turns observations into codes. forward, if any, reads a code and
    an action and guesses the next code; a slow copy of the encoder supplies
    what it should have guessed, and `objectives` on the codes themselves,
    such as VarianceFloor and Decorrelation, keep them from all becoming the
    same. inverse, if any, reads a code and the next one and guesses the
    action: a score for each of `actions`, or for vectors of `action_width`
    numbers the outputs of MixtureLikelihood(guesses). All of them teach the
    one encoder.

    The encoder may remember, with the time constants given here. The others
    read one row at a time. All are CPU networks of one batch size.
    """

    def __init__(self, encoder, *, dt, tau_m, tau_r, forward=None, inverse=None, actions=None, action_width=None,
                 guesses=3, objectives=None, slow_rate=0.02, forward_weight=1.0, inverse_weight=1.0, **options):
        self.encoder, self._objectives = SignalTrainer(encoder, dt=dt, tau_m=tau_m, tau_r=tau_r, **options), objectives
        self.actions = Actions(actions, action_width)
        self.observation_width = encoder._layers[0].inputs
        self.width = encoder._layers[-1].outputs
        self.forward = self.inverse = None
        if forward is not None:
            self.forward = self._head(forward, self.width + self.actions.width, self.width, "forward", options)
        if self.actions.discrete:
            self._action_error, inverse_outputs = ChoiceLikelihood(inverse_weight), self.actions.width
        else:
            self._action_error = MixtureLikelihood(guesses, inverse_weight)
            inverse_outputs = self._action_error.outputs(self.actions.width)
        if inverse is not None:
            self.inverse = self._head(inverse, 2 * self.width, inverse_outputs, "inverse", options)
        self._code_error, self._kept = SquaredError(forward_weight), Workspace()
        self.slow = None
        if forward is not None and slow_rate is not None:
            self.slow = SlowCopy(encoder, rate=slow_rate)
            self._slow_encoder = SignalTrainer(self.slow.network, dt=dt, tau_m=tau_m, tau_r=tau_r)

    @staticmethod
    def _head(network, inputs, outputs, name, options):
        if (network._layers[0].inputs, network._layers[-1].outputs) != (inputs, outputs):
            raise ValueError(f"{name} needs {inputs} inputs and {outputs} outputs")
        return RowTrainer(network, **options)

    def encode(self, observations, *, fresh=True):
        """The codes of a block of observations, of shape (steps, batch, width)."""
        return self.encoder.forward(observations, fresh=fresh)

    def predict(self, codes, actions):
        """The codes that the forward model expects after an action in each row of codes, flat."""
        codes = rows_of(codes, self.width, "codes")
        rows = len(codes) // self.width
        taken = self.actions.inputs(actions, self.actions.known(actions, rows))
        return self.forward.rows(beside(self._kept, "forward", (codes, self.width), (taken, self.actions.width)))

    def infer(self, codes, later):
        """What could have led from each row of codes to its row of later codes.

        For each row, the probability of every action, or for vectors a list of
        guesses, most probable first, as (probability, vector, variances).
        """
        answers = self._answers(codes, later)
        size = self.inverse._outputs
        rows = (answers[start:start + size] for start in range(0, len(answers), size))
        if self.actions.discrete:
            return [tuple(probabilities(row)) for row in rows]
        return [self._action_error.read(row) for row in rows]

    def propose(self, codes, later, count):
        """The `count` actions most likely to lead from each row of codes to its row of later codes, likeliest first."""
        return leading(self.actions, self._action_error, self._answers(codes, later), count)

    def _answers(self, codes, later):
        """The inverse model's outputs, which live as long as its next ones."""
        return self.inverse.rows(beside(self._kept, "inverse", (rows_of(codes, self.width, "codes"), self.width),
                                        (rows_of(later, self.width, "later"), self.width)))

    def learn(self, observations, actions, *, eta) -> dict:
        """Teach every network from one block, and return each one's loss.

        observations have shape (steps + 1, batch, inputs) and start from rest;
        actions lists the steps' actions, batch by batch. A None among actions,
        or a vector with a number that is not one, is where nothing is known
        to connect two observations, as between episodes.
        """
        codes = self.encoder.forward(observations)
        steps, batch, width = codes.shape
        rows, frame = (steps - 1) * batch, batch * width
        if not rows:
            raise ValueError("learning needs at least two observations in a row")
        flat_codes = codes.cast("B").cast("f")
        now, later = flat_codes[:rows * width], flat_codes[frame:]
        known = self.actions.known(actions, rows)
        taken = self.actions.inputs(actions, known)
        signals, losses = self.encoder.signals, {}
        if self.forward is not None:
            self._teach_forward(observations, now, later, taken, known, signals, losses)
        if self.inverse is not None:
            self._teach_inverse(now, later, taken, known, signals, losses)
        if self._objectives is not None:
            asked, backend = self._kept.take("asked", len(signals)), _cpu_backend()
            backend.fill_values(asked, 0.0)
            self._objectives.add(codes, asked)
            losses.update(self._objectives.losses)
            backend.add_scaled(signals, asked, 1.0 / steps)
        self.encoder.backward()
        for trainer in (self.encoder, self.forward, self.inverse):
            if trainer is not None:
                trainer.step(eta)
        if self.slow is not None:
            self.slow.follow()
        return losses

    def _teach_forward(self, observations, now, later, taken, known, signals, losses):
        width, size, backend = self.width, self.width + self.actions.width, _cpu_backend()
        wanted, targets = later, self._kept.take("targets", len(later))
        if self.slow is not None:
            frames = self._slow_encoder.forward(observations).cast("B").cast("f")
            wanted = frames[len(frames) - len(later):]
        backend.copy_known_rows(known, wanted, targets)
        guess = self.forward.rows(beside(self._kept, "forward", (now, width), (taken, self.actions.width)))
        shaped = frames_view(guess, (len(known), width))
        losses["forward"] = self._code_error.add(shaped, self.forward.signals, targets=targets)
        below = self.forward.backward(input_signals=self._kept.take("below", len(known) * size))
        backend.hand_back_signals(below, size, 0, width, self.encoder._batch / len(known),
                                  memoryview(signals)[:len(now)])

    def _teach_inverse(self, now, later, taken, known, signals, losses):
        width, backend = self.width, _cpu_backend()
        guess = self.inverse.rows(beside(self._kept, "inverse", (now, width), (later, width)))
        shaped = frames_view(guess, (len(known), self.inverse._outputs))
        if self.actions.discrete:
            losses["inverse"] = self._action_error.add(shaped, self.inverse.signals, answers=taken)
        else:
            targets = self._kept.take("targets", len(taken))
            backend.copy_known_rows(known, taken, targets)
            losses["inverse"] = self._action_error.add(shaped, self.inverse.signals, targets=targets)
        below = self.inverse.backward(input_signals=self._kept.take("below", len(known) * 2 * width))
        parts = memoryview(signals)
        backend.hand_back_signals(below, 2 * width, 0, width, self.encoder._batch / len(known), parts[:len(now)])
        backend.hand_back_signals(below, 2 * width, width, width, 1.0, parts[len(signals) - len(now):])

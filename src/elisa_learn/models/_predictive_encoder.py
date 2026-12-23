"""An encoder that learns what matters from what happens next and from what was done."""

from __future__ import annotations

from typing import TYPE_CHECKING, SupportsIndex

from .._credit import RowTrainer, SignalTrainer, SlowCopy
from .._credit._buffers import Workspace, frames_view
from .._layers import _cpu_backend
from ..objectives import ChoiceLikelihood, MixtureLikelihood, SquaredError, probabilities
from ._buffers import Actions, beside, leading, rows_of

if TYPE_CHECKING:
    from array import array
    from collections.abc import Sequence

    from typing_extensions import Unpack

    from .._network import MultilayerGLE
    from .._types import Floats, NetworkFrames, Numbers, RowOptions
    from ..objectives._collection import Objectives
    from ..objectives._outcomes import Guess
    from ._buffers import ActionRows, Proposals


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
    encoder: SignalTrainer

    def __init__(self, encoder: MultilayerGLE, *, dt: float, tau_m: float, tau_r: float,
                 forward: MultilayerGLE | None = None, inverse: MultilayerGLE | None = None,
                 actions: SupportsIndex | None = None, action_width: SupportsIndex | None = None, guesses: int = 3,
                 objectives: Objectives | None = None, slow_rate: float = 0.02, forward_weight: float = 1.0,
                 inverse_weight: float = 1.0, **options: Unpack[RowOptions]) -> None:
        self.encoder, self._objectives = SignalTrainer(encoder, dt=dt, tau_m=tau_m, tau_r=tau_r, **options), objectives
        self.actions: Actions = Actions(actions, action_width)
        self.observation_width: int = encoder._layers[0].inputs
        self.width: int = encoder._layers[-1].outputs
        self.forward: RowTrainer | None = None
        self.inverse: RowTrainer | None = None
        if forward is not None:
            self.forward = self._head(forward, self.width + self.actions.width, self.width, "forward", options)
        self._action_error: ChoiceLikelihood | MixtureLikelihood
        if self.actions.discrete:
            self._action_error, inverse_outputs = ChoiceLikelihood(inverse_weight), self.actions.width
        else:
            self._action_error = MixtureLikelihood(guesses, inverse_weight)
            inverse_outputs = self._action_error.outputs(self.actions.width)
        if inverse is not None:
            self.inverse = self._head(inverse, 2 * self.width, inverse_outputs, "inverse", options)
        self._code_error, self._kept = SquaredError(forward_weight), Workspace()
        self.slow: SlowCopy | None = None
        if forward is not None and slow_rate is not None:
            self.slow = SlowCopy(encoder, rate=slow_rate)
            self._slow_encoder = SignalTrainer(self.slow.network, dt=dt, tau_m=tau_m, tau_r=tau_r)

    @staticmethod
    def _head(network: MultilayerGLE, inputs: int, outputs: int, name: str, options: RowOptions) -> RowTrainer:
        if (network._layers[0].inputs, network._layers[-1].outputs) != (inputs, outputs):
            raise ValueError(f"{name} needs {inputs} inputs and {outputs} outputs")
        return RowTrainer(network, **options)

    def encode(self, observations: NetworkFrames, *, fresh: bool = True) -> memoryview[float]:
        """The codes of a block of observations, of shape (steps, batch, width)."""
        return self.encoder.forward(observations, fresh=fresh)

    def predict(self, codes: Numbers, actions: ActionRows) -> memoryview[float]:
        """The codes that the forward model expects after an action in each row of codes, flat."""
        flat_codes = rows_of(codes, self.width, "codes")
        rows = len(flat_codes) // self.width
        taken = self.actions.inputs(actions, self.actions.known(actions, rows))
        return self._present(self.forward, "forward").rows(
            beside(self._kept, "forward", (flat_codes, self.width), (taken, self.actions.width)))

    def infer(self, codes: Numbers, later: Numbers) -> list[tuple[float, ...]] | list[list[Guess]]:
        """What could have led from each row of codes to its row of later codes.

        For each row, the probability of every action, or for vectors a list of
        guesses, most probable first, as (probability, vector, variances).
        """
        answers = self._answers(codes, later)
        size, error = self._present(self.inverse, "inverse")._outputs, self._action_error
        rows = (answers[start:start + size] for start in range(0, len(answers), size))
        if isinstance(error, MixtureLikelihood):
            return [error.read(row) for row in rows]
        return [tuple(probabilities(row)) for row in rows]

    def propose(self, codes: Numbers, later: Numbers, count: int) -> Proposals:
        """The `count` actions most likely to lead from each row of codes to its row of later codes, likeliest first."""
        return leading(self.actions, self._action_error, self._answers(codes, later), count)

    @staticmethod
    def _present(model: RowTrainer | None, name: str) -> RowTrainer:
        """The model of this name, which only some encoders have."""
        if model is None:
            raise AttributeError(f"this encoder was made without a model for {name}")
        return model

    def _answers(self, codes: Numbers, later: Numbers) -> memoryview[float]:
        """The inverse model's outputs, which live as long as its next ones."""
        return self._present(self.inverse, "inverse").rows(beside(self._kept, "inverse", (rows_of(codes, self.width, "codes"), self.width),
                                        (rows_of(later, self.width, "later"), self.width)))

    def learn(self, observations: NetworkFrames, actions: ActionRows, *, eta: float) -> dict[str, float]:
        """Teach every network from one block, and return each one's loss.

        observations have shape (steps + 1, batch, inputs) and start from rest;
        actions lists the steps' actions, batch by batch. A None among actions,
        or a vector with a number that is not one, is where nothing is known
        to connect two observations, as between episodes.
        """
        codes = self.encoder.forward(observations)
        steps, batch, width = codes.shape  # type: ignore[misc]  # every view has a shape
        rows, frame = (steps - 1) * batch, batch * width
        if not rows:
            raise ValueError("learning needs at least two observations in a row")
        flat_codes = codes.cast("B").cast("f")
        now, later = flat_codes[:rows * width], flat_codes[frame:]
        known = self.actions.known(actions, rows)
        taken = self.actions.inputs(actions, known)
        signals = self.encoder.signals
        losses: dict[str, float] = {}
        if self.forward is not None:
            self._teach_forward(self.forward, observations, now, later, taken, known, signals, losses)
        if self.inverse is not None:
            self._teach_inverse(self.inverse, now, later, taken, known, signals, losses)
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

    def _teach_forward(self, forward: RowTrainer, observations: NetworkFrames, now: memoryview[float],
                       later: memoryview[float], taken: Floats, known: Sequence[int], signals: array[float],
                       losses: dict[str, float]) -> None:
        width, size, backend = self.width, self.width + self.actions.width, _cpu_backend()
        wanted, targets = later, self._kept.take("targets", len(later))
        if self.slow is not None:
            frames = self._slow_encoder.forward(observations).cast("B").cast("f")
            wanted = frames[len(frames) - len(later):]
        backend.copy_known_rows(known, wanted, targets)
        guess = forward.rows(beside(self._kept, "forward", (now, width), (taken, self.actions.width)))
        shaped = frames_view(guess, (len(known), width))
        losses["forward"] = self._code_error.add(shaped, forward.signals, targets=targets)
        below = forward.backward(input_signals=self._kept.take("below", len(known) * size))
        backend.hand_back_signals(below, size, 0, width, self.encoder._batch / len(known),
                                  memoryview(signals)[:len(now)])

    def _teach_inverse(self, inverse: RowTrainer, now: memoryview[float], later: memoryview[float], taken: Floats,
                       known: Sequence[int], signals: array[float], losses: dict[str, float]) -> None:
        width, backend = self.width, _cpu_backend()
        guess = inverse.rows(beside(self._kept, "inverse", (now, width), (later, width)))
        shaped = frames_view(guess, (len(known), inverse._outputs))
        if self.actions.discrete:
            losses["inverse"] = self._action_error.add(shaped, inverse.signals, answers=taken)
        else:
            targets = self._kept.take("targets", len(taken))
            backend.copy_known_rows(known, taken, targets)
            losses["inverse"] = self._action_error.add(shaped, inverse.signals, targets=targets)
        below = inverse.backward(input_signals=self._kept.take("below", len(known) * 2 * width))
        parts = memoryview(signals)
        backend.hand_back_signals(below, 2 * width, 0, width, self.encoder._batch / len(known), parts[:len(now)])
        backend.hand_back_signals(below, 2 * width, width, width, 1.0, parts[len(signals) - len(now):])

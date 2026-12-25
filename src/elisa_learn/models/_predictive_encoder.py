"""An encoder that learns what matters from what happens next and from what was done."""

from __future__ import annotations

from array import array
from ctypes import byref, memmove
from functools import cached_property
from typing import TYPE_CHECKING, Any, SupportsIndex

from .._callers import refuse_own
from .._credit import RowTrainer, SignalTrainer, SlowCopy
from .._credit._buffers import Workspace, frames_view, zeros
from .._credit._calls import SETTING as _LAYERS, checked
from .._handles import RUNNING, still_running
from .._library_calls import lend, quick, real
from .._owned import at_home
from ..objectives import ChoiceLikelihood, MixtureLikelihood, SquaredError, probabilities
from ._buffers import Actions, beside, leading, rows_of
from ._code_learners import JUDGE, SETTING, Judge, Learner, decays_of, form_of, lent, prepared
from ._planning import copy_of

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from .._network import MultilayerGLE
    from .._types import NetworkFrames, Numbers, RowOptions
    from ..objectives._collection import Objectives
    from ..objectives._outcomes import Guess
    from ._buffers import ActionRows, Proposals

# What the library answers where somebody judged the codes with a loss that is no number.
_UNJUDGED = 2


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
        to connect two observations, as between episodes. Where one of the
        objectives raises an error, no weight has moved.
        """
        frames, (steps, batch) = self.encoder._framed(observations)
        rows = (steps - 1) * batch
        if not rows:
            raise ValueError("learning needs at least two observations in a row")
        done, judged = self.actions.rows(actions, rows), _Judged(self._objectives, (steps, batch, self.width))
        self._refuse_own()
        learners = [None if trainer is None else prepared(trainer, eta) for trainer in (self.encoder, self.forward, self.inverse)]
        slow, found = None if self.slow is None else at_home(self.slow.network), array("d", bytes(24))
        assert learners[0] is not None  # there always is an encoder
        networks = (*(None if learner is None else learner[1] for learner in learners), slow)
        handle = self._teaching.held((learners[0][0], form_of(self.actions, self._action_error), self._code_error.weight,
                                      self._action_error.weight), networks, decays_of(self.encoder))
        status = quick("encoder_learn")(handle.number, *(part for network in networks for part in lent(network)), *lend(frames),
                                        *lend(done["choices"]), *lend(done["vectors"]), real(eta),
                                        real(0.0 if self.slow is None else self.slow.rate), judged.lent(), *lend(found))
        judged.raise_failure()
        if status == RUNNING:
            raise still_running(handle.key) or RuntimeError("this encoder is learning already")
        if status == _UNJUDGED:
            raise ValueError("what the objectives say of the codes is not a number")
        for trainer in (self.encoder, self.forward, self.inverse, self.slow):
            if trainer is not None:
                checked(_LAYERS if status == SETTING else status, trainer.network, self.encoder._timing["dt"],
                        "the networks must keep the shapes they had when the encoder was made")
                trainer.network._block_learner.continues = False
        heads = {"forward": self.forward, "inverse": self.inverse}
        losses = {name: loss for (name, head), loss in zip(heads.items(), found[1:]) if head is not None}
        if self._objectives is not None:
            losses.update(self._objectives.losses)
        return losses

    @cached_property
    def _teaching(self) -> Learner:
        return Learner("encoder")

    def _refuse_own(self) -> None:
        """Refuse what the library cannot teach, or would pass over."""
        instead = "learn() teaches every network in one call of the library's"
        if self.encoder.network.device != "cpu":
            raise ValueError("learn() teaches encoders on the CPU")
        refuse_own(self.encoder, SignalTrainer, ("forward", "backward", "step"), instead)
        for head in (self.forward, self.inverse):
            if head is not None:
                if self.encoder._credit == "traces":
                    raise ValueError("an encoder with credit by traces hears nothing of a model: leave forward and inverse out")
                refuse_own(head, RowTrainer, ("rows", "backward", "step"), instead)
        if self.slow is not None:
            refuse_own(self.slow, SlowCopy, ("follow",), instead)


class _Judged:
    """Lets the library ask what objectives say of a block's codes, and raises what they raised once it has returned."""

    def __init__(self, objectives: Objectives | None, shape: tuple[int, int, int]) -> None:
        self._objectives, self._shape = objectives, shape
        self._error: BaseException | None = None
        self._native = None if objectives is None else Judge(None, JUDGE(self._ask))

    def lent(self) -> Any:  # noqa: ANN401 - what ctypes passes as it is
        return None if self._native is None else byref(self._native)

    def raise_failure(self) -> None:
        if self._error is not None:
            raise self._error

    def _ask(self, _: int | None, codes: int, signals: int, count: int) -> float:
        # Objectives of the caller's own may keep what they are given, so it lies in memory of Python's.
        assert self._objectives is not None  # the library asks nobody otherwise
        try:
            asked = zeros(count)
            loss = self._objectives.add(frames_view(copy_of("f", codes, count), self._shape), asked)
            memmove(signals, asked.buffer_info()[0], 4 * count)
            return loss
        except BaseException as error:  # noqa: BLE001 - raised again once the library has returned
            self._error = error
            return float("nan")

"""Epoch loops for a population: every network trains on its own sequence, pass after pass."""

from __future__ import annotations

from functools import partial
from operator import index
from typing import TYPE_CHECKING, SupportsIndex

from ._held_out_score import HeldOutScore
from .networks._between_passes import BetweenPasses
from .networks._learner_fit import LearnerFit
from ._history import FitHistory, _min_delta
from ._workflow import _repeat

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from typing_extensions import Self, Unpack

    from ._types import (Checkpoint, Dynamics, EvaluationSettings, FilePath, FitPlan, LayerShape, ObservedPlan, Floats,
                         PopulationFrames, PopulationStep, PopulationTraining, Schedule, Timing)
    from ._workflow import Between


def _spread(epoch: int, epochs: int, history: FitHistory[tuple[float, ...]]) -> str:
    """One line with a pass's lowest, mean and highest loss, its mean validation loss and score, and its time."""
    losses = history[-1]
    line = (f"epoch {epoch + 1}/{epochs}: loss {min(losses):.6g} lowest, {sum(losses) / len(losses):.6g} mean, "
            f"{max(losses):.6g} highest")
    line += f", validation {_mean(history.validation[-1]):.6g} mean" if history.validation else ""
    line += f", score {_mean(history.scores[-1]):.6g} mean" if history.scores else ""
    return line + f", {history.seconds[-1]:.3g} s"


def _mean(losses: tuple[float, ...]) -> float:
    return sum(losses) / len(losses)


class PopulationFitting:
    """The epoch loop `GLEPopulation.fit` runs, for any class that trains many networks of one shape together.

    `fit` decides everything from what the population's own methods return,
    so a class that offers them gets `GLEPopulation`'s fit: patience, the
    best epoch, checkpoints and schedules alike. A subclass provides:

    - `train(inputs, targets, **settings)` and `evaluate(inputs, targets,
      **settings)`, each returning one loss per network;
    - `reset_state()`, `state_dicts()`, `load_state_dicts(checkpoints)` and
      `save(path)`, as GLEPopulation has them;
    - `_count`, the number of networks, and `_shape`, each layer's batch,
      inputs and outputs, as `(batch, inputs, outputs)` triples;
    - `_sequences(inputs, targets)`, each network's packed inputs and
      targets and the number of frames they hold.

    It may override `_scores(score)`, which turns what `score(self)` returns
    into one number per network, `_prepared_score(score)`, which gives the
    part of a HeldOutScore that is for the networks here, `_report(line)`,
    which prints a line of `verbose`, and `_native_fit`, which may take every
    pass at once. elisa-distributed's
    DistributedPopulation, whose networks are shared out among processes,
    is one such class. One whose `_native_fit` also takes `between`, a
    BetweenPasses, says so with `_library_observes`.
    """

    if TYPE_CHECKING:
        _count: int
        _shape: Sequence[LayerShape]

        def train(self, inputs: PopulationFrames, targets: PopulationFrames,
                  **settings: Unpack[PopulationTraining]) -> tuple[float, ...]: ...
        def evaluate(self, inputs: PopulationFrames, targets: PopulationFrames,
                     **settings: Unpack[EvaluationSettings]) -> tuple[float, ...]: ...
        def predict(self, inputs: PopulationFrames, **settings: Unpack[EvaluationSettings]) -> list[memoryview[float]]: ...
        def reset_state(self) -> None: ...
        def state_dicts(self) -> list[Checkpoint]: ...
        def load_state_dicts(self, checkpoints: Iterable[Checkpoint]) -> None: ...
        def save(self, path: FilePath) -> None: ...
        def _sequences(self, inputs: PopulationFrames,
                       targets: PopulationFrames) -> tuple[Sequence[Floats], Sequence[Floats], int]: ...

    _library_observes = False

    def fit(self, inputs: PopulationFrames, targets: PopulationFrames, *, epochs: SupportsIndex, dt: float,
            tau_m: float, tau_r: float, eta: float, chunk_steps: SupportsIndex | None = None,
            schedule: Schedule | None = None, reset_each_epoch: bool = True,
            callback: Callable[[int, tuple[float, ...]], object] | None = None,
            validation: tuple[PopulationFrames, PopulationFrames] | None = None,
            score: Callable[[Self], Iterable[float]] | HeldOutScore | None = None,
            patience: SupportsIndex | None = None, restore_best: bool = False, min_delta: float = 0.0,
            shuffle: bool = False, hold: SupportsIndex = 1, seed: SupportsIndex = 0, verbose: bool = False,
            checkpoint: FilePath | None = None, resume: FilePath | None = None, repeat: SupportsIndex = 1,
            **settings: Unpack[PopulationStep]) -> FitHistory[tuple[float, ...]]:
        """Train every network for `epochs` passes over its sequence and return each pass's mean losses.

        The arguments work as MultilayerGLE.fit describes, with one sequence
        per network as `train` takes them. Each entry of the returned
        FitHistory holds one mean loss per network, and callback(epoch,
        losses) stops training by returning False. verbose=True prints each
        pass's lowest, mean and highest loss. shuffle=True puts every
        network's sequence in the same new order each pass.

        validation, an (inputs, targets) pair with one sequence per network,
        is evaluated from rest after each pass; its entries hold one loss per
        network. Patience, restore_best, a schedule's observe(loss) and a
        checkpoint with validation data follow the mean validation loss over
        the networks, and the mean training loss without it. checkpoint, a
        path, is saved after each pass, or after each new best with
        validation data or a score. With repeat=n each frame lasts n steps.
        resume, a path, keeps the whole fit, as for MultilayerGLE.

        score, a function, is called as score(population) after each pass
        and returns one number per network where higher is better. FitHistory
        keeps them in `scores`, and with a score, patience, restore_best and
        the best pass follow the mean score instead of the validation loss.
        A new best must beat the best pass by more than min_delta.
        """
        epochs = index(epochs)
        if epochs < 0:
            raise ValueError("epochs must not be negative")
        if validation is None and score is None and (patience is not None or restore_best):
            raise ValueError("patience and restore_best need validation data or a score")
        if patience is not None and index(patience) < 1:
            raise ValueError("patience must be at least 1")
        min_delta = _min_delta(min_delta)
        sources, wanted, given = self._sequences(inputs, targets)
        if given == 0:
            raise ValueError("targets must contain at least one frame")
        repeat, hold = _repeat(repeat), index(hold)
        if hold < 1 or given % hold:
            raise ValueError("hold must be at least 1 and divide the number of frames")
        length = given * repeat if chunk_steps is None else index(chunk_steps)
        if length < 1:
            raise ValueError("chunk_steps must be at least 1")
        timing: Dynamics = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}
        if isinstance(score, HeldOutScore):
            score = self._prepared_score(score)
        between = self._between(epochs, schedule, callback, score, checkpoint, resume, verbose)
        history: FitHistory[tuple[float, ...]] | None = None
        best_state: list[Checkpoint] | None = None
        plan: FitPlan = {
            "patience": index(patience or 0), "restore_best": bool(restore_best), "min_delta": min_delta,
            "chunk_steps": min(length, given * repeat), "repeat": repeat, "shuffle": bool(shuffle), "hold": hold,
            "seed": index(seed), "reset_each_epoch": bool(reset_each_epoch)}
        if self._library_observes or between.idle:
            observed: ObservedPlan = {**plan, "between": between} if self._library_observes else {**plan}
            history = self._native_fit((inputs, targets), (sources, wanted), given * repeat, epochs, schedule,
                                       (dt, tau_m, tau_r, eta), validation, settings, **observed)
        if history is None:
            if resume is not None:
                raise self._unkept(epochs, schedule, given * repeat, (dt, tau_m, tau_r, eta), settings)
            history = FitHistory()
        elif between.handed_over:
            best_state = between.best_states(history)
        else:
            return history
        if not epochs:
            return history
        threads = settings.get("threads")
        if isinstance(score, HeldOutScore):
            between.score = partial(score.of_population, repeat=repeat, threads=threads, **timing)
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        LearnerFit(
            (len(sources), batch, width, outputs), self._count, eta,
            train=lambda frames, targets, rate: self.train(
                *self._lessons(frames, targets), **{**settings, "eta": rate, **timing}),  # type: ignore[typeddict-item]  # as given
            examine=None if validation is None else lambda: self.evaluate(
                *validation, from_rest=True, threads=threads, repeat=repeat, **timing),
            rest=self.reset_state if reset_each_epoch else None, kept=self.state_dicts, restore=self.load_state_dicts,
            save=self.save, between=between, best=best_state,
        ).run(_joined(sources), _joined(wanted), history, len(history) if between.ended else epochs, **plan)
        return history

    def _between(self, *between: Unpack[Between]) -> BetweenPasses:
        """What a fit does between its passes, as the library's side of it takes it."""
        return BetweenPasses(*between, scores=self._scores, mean=_mean, line=_spread, report=self._report)

    def _unkept(self, epochs: int, schedule: Schedule | None, steps: int, timing: Timing, settings: PopulationStep) -> ValueError:
        """Why this fit cannot be kept."""
        return ValueError(f"resume needs a fit that the library takes, and {type(self).__name__} trains in its own way")

    def _native_fit(self, lessons: tuple[PopulationFrames, PopulationFrames],
                    sequences: tuple[Sequence[Floats], Sequence[Floats]], steps: int, epochs: int,
                    schedule: Schedule | None, timing: Timing,
                    validation: tuple[PopulationFrames, PopulationFrames] | None, settings: PopulationStep,
                    **plan: Unpack[ObservedPlan]) -> FitHistory[tuple[float, ...]] | None:
        """The history of every pass, taken in one call to the library, or None where Python has to take them."""
        return None

    def _prepared_score(self, score: HeldOutScore) -> HeldOutScore:
        """The score of the networks here, checked for all networks."""
        score.prepare(self._count, *self._shape[0][:2], self._shape[-1][2])
        return score

    def _report(self, line: str) -> None:
        """Show one line of what `verbose` asks for."""
        print(line)

    def _scores(self, score: Callable[[Self], Iterable[float]]) -> tuple[float, ...]:
        """The scores `score` gives this population, one number per network."""
        scores = tuple(map(float, score(self)))
        if len(scores) != self._count:
            raise ValueError(f"score must return one number per network, {self._count}, not {len(scores)}")
        return scores

    @staticmethod
    def _lessons(inputs: memoryview[float], targets: memoryview[float]) -> tuple[PopulationFrames, PopulationFrames]:
        """The inputs and targets of a chunk as `train` takes them: a sequence for each network."""
        return _apart(inputs), _apart(targets)


def _joined(sequences: Sequence[Floats]) -> Floats:
    """Every network's frames one after another."""
    if len(sequences) == 1:
        return sequences[0]
    return memoryview(b"".join(memoryview(sequence).cast("B") for sequence in sequences)).cast("f")


def _apart(frames: memoryview[float]) -> list[memoryview[float]]:
    """Each network's part of a population's frames."""
    networks, *shape = frames.shape  # type: ignore[misc]  # a memoryview has one
    flat, size = frames.cast("B"), frames.nbytes // networks
    return [flat[place * size:(place + 1) * size].cast("f", shape) for place in range(networks)]

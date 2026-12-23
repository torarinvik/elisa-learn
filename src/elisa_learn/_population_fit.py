"""Epoch loops for a population: every network trains on its own sequence, pass after pass."""

from __future__ import annotations

from functools import partial
from math import isfinite
from operator import index
from time import perf_counter
from typing import TYPE_CHECKING, SupportsIndex

from ._held_out_score import HeldOutScore
from .networks._between_passes import BetweenPasses
from ._history import FitHistory, _min_delta, _sets_best, _waited
from ._workflow import _chunk, _repeat, _shuffle_order, _shuffled_chunk

if TYPE_CHECKING:
    from array import array
    from collections.abc import Callable, Iterable, Sequence

    from typing_extensions import Self, Unpack

    from ._types import (Checkpoint, Dynamics, EvaluationSettings, FilePath, LayerShape, ObservedPlan, Floats,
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
    into one number per network, `_report(line)`, which prints a line of
    `verbose`, and `_native_fit`, which may take every pass at once. elisa-distributed's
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
            score.prepare(self._count, *self._shape[0][:2], self._shape[-1][2])
        between = self._between(epochs, schedule, callback, score, checkpoint, resume, verbose)
        history: FitHistory[tuple[float, ...]] | None = None
        best_state: list[Checkpoint] | None = None
        if self._library_observes or between.idle:
            plan: ObservedPlan = {
                "patience": index(patience or 0), "restore_best": bool(restore_best), "min_delta": min_delta,
                "chunk_steps": min(length, given * repeat), "repeat": repeat, "shuffle": bool(shuffle), "hold": hold,
                "seed": index(seed), "reset_each_epoch": bool(reset_each_epoch)}
            if self._library_observes:
                plan["between"] = between
            history = self._native_fit((inputs, targets), (sources, wanted), given * repeat, epochs, schedule,
                                       (dt, tau_m, tau_r, eta), validation, settings, **plan)
        if history is None:
            if resume is not None:
                raise ValueError("resume needs a fit that the library takes")
            history = FitHistory()
        elif between.handed_over:
            best_state = between.best_states(history)
        else:
            return history
        if isinstance(score, HeldOutScore):
            score = partial(score.of_population, repeat=repeat, threads=settings.get("threads"), **timing)
        waited, limit = _waited(history), None if patience is None else index(patience)
        observe = getattr(schedule, "observe", None)
        for epoch in range(len(history), 0 if between.ended else epochs):
            if limit is not None and waited >= limit:
                break
            started = perf_counter()
            settings_now: PopulationTraining = {**settings, "eta": eta if schedule is None else schedule(epoch), **timing}
            if reset_each_epoch:
                self.reset_state()
            order = _shuffle_order(given // hold, index(seed) + epoch) if shuffle else None
            history.append(self._fit_pass(sources, wanted, given * repeat, length, repeat, settings_now, order, hold))
            if not all(map(isfinite, history[-1])):
                raise FloatingPointError(f"a loss became {history[-1]} at epoch {epoch}; lower eta")
            if validation is not None:
                history.validation.append(self.evaluate(*validation, from_rest=True, threads=settings.get("threads"),
                                                        repeat=repeat, **timing))
            if score is not None:
                history.scores.append(self._scores(score))
            if validation is not None or score is not None:
                if _sets_best(history, _mean, min_delta):
                    history.best_epoch, waited = epoch, 0
                    best_state = self.state_dicts() if restore_best else None
                else:
                    waited += 1
            history.seconds.append(perf_counter() - started)
            if observe is not None:
                observe(_mean(history.validation[-1] if validation is not None else history[-1]))
            if checkpoint is not None and (history.best_epoch == epoch or (validation is None and score is None)):
                self.save(checkpoint)
            if verbose:
                self._report(_spread(epoch, epochs, history))
            if callback is not None and callback(epoch, history[-1]) is False:
                break
        if best_state is not None:
            self.load_state_dicts(best_state)
        return history

    def _between(self, *between: Unpack[Between]) -> BetweenPasses:
        """What a fit does between its passes, as the library's side of it takes it."""
        return BetweenPasses(*between, scores=self._scores, mean=_mean, line=_spread, report=self._report)

    def _native_fit(self, lessons: tuple[PopulationFrames, PopulationFrames],
                    sequences: tuple[Sequence[Floats], Sequence[Floats]], steps: int, epochs: int,
                    schedule: Schedule | None, timing: Timing,
                    validation: tuple[PopulationFrames, PopulationFrames] | None, settings: PopulationStep,
                    **plan: Unpack[ObservedPlan]) -> FitHistory[tuple[float, ...]] | None:
        """The history of every pass, taken in one call to the library, or None where Python has to take them."""
        return None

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
    def _shuffled_training(sources: Sequence[Floats], targets: Sequence[Floats], order: array[int], start: int,
                           stop: int, batch: int, widths: tuple[int, int], hold: int,
                           repeat: int) -> tuple[PopulationFrames, PopulationFrames]:
        """Preserve per-network sequences for trainers that do not accept a packed population."""
        pairs = [_shuffled_chunk(source, target, order, start, stop, batch, widths, hold, repeat)
                 for source, target in zip(sources, targets)]
        return [frames for frames, _ in pairs], [wanted for _, wanted in pairs]

    def _fit_pass(self, sources: Sequence[Floats], wanted: Sequence[Floats], steps: int, length: int, repeat: int,
                  settings: PopulationTraining, order: array[int] | None, hold: int) -> tuple[float, ...]:
        """Train every network on its sequence in chunks of `length` steps and return each one's mean loss."""
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        totals = [0.0] * self._count
        for start in range(0, steps, length):
            stop = min(start + length, steps)
            if order is None:
                frames = [_chunk(source, start, stop, batch, width, repeat) for source in sources]
                targets = [_chunk(target, start, stop, batch, outputs, repeat) for target in wanted]
            else:
                frames, targets = self._shuffled_training(sources, wanted, order, start, stop, batch,
                                                          (width, outputs), hold, repeat)
            losses = self.train(frames, targets, **settings)
            # Release both buffers before gathering the next chunk.
            del frames, targets
            totals = [total + loss * (stop - start) for total, loss in zip(totals, losses)]
        return tuple(total / steps for total in totals)

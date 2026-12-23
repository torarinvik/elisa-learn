"""Learning something new without losing what was learned before."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING

from elisa_learn.estimation import ChangeDetector
from elisa_learn.objectives import SquaredError
from elisa_learn.plasticity import ContextAdapters, Importance, Protection, Rehearsal

from .harness import Benchmark, explained, learner, lesson, random_function

if TYPE_CHECKING:
    from elisa_learn import RowTrainer
    from .harness import Arm, Meter

INPUTS, HIDDEN, BATCH = 6, 48, 32


class Rules:
    """Two rules for the same inputs, each the opposite of the other. Two more inputs say which one holds."""

    WIDTH = INPUTS + 2

    def __init__(self, seed: int) -> None:
        self._generator, self._rule = Random(seed), random_function(INPUTS, seed)

    def rows(self, context: int, count: int = BATCH, *, told: bool = True) -> tuple[array[float], array[float]]:
        inputs, targets = array("f"), array("f")
        for _ in range(count):
            row = [self._generator.gauss(0, 1) for _ in range(INPUTS)]
            inputs.extend((*row, float(told and context == 0), float(told and context == 1)))
            targets.append(self._rule(row) * (1 - 2 * context))
        return inputs, targets


def well(world: Rules, trainer: RowTrainer, context: int, *, told: bool = True, gates: ContextAdapters | None = None,
         count: int = 256) -> float:
    inputs, targets = world.rows(context, count, told=told)
    packed = gates.packed_gates([context] * count) if gates else None
    return explained(trainer.rows(inputs, gates=packed), targets)


def conflict(way: str) -> Arm:
    """Learn the first rule, and then the second. The score is the worse of the two afterwards."""
    def arm(meter: Meter, seed: int, lessons: int = 1200) -> None:
        world, trainer = Rules(seed), learner((Rules.WIDTH, HIDDEN, 1), seed=seed)
        kept = Rehearsal(512, seed=seed, inputs=Rules.WIDTH, targets=1) if way == "rehearsal" else None
        protection = Protection(trainer, strength=3000.0) if way == "protected" else None
        gates = ContextAdapters(trainer, 2) if way == "gates" else None
        for context in (0, 1):
            if gates and context:
                for first in range(0, lessons, 100):
                    done = min(lessons, first + 100)
                    rows = (done - first) * BATCH
                    inputs, targets = world.rows(context, rows)
                    with meter.learning():
                        gates.fit(inputs, targets, array("I", [context]) * rows, SquaredError(), batch=BATCH, eta=0.1)
                    if done % 100 == 0:
                        meter.score(min(well(world, trainer, place, gates=gates) for place in (0, 1)), done * BATCH)
                continue
            for done in range(1, lessons + 1):
                inputs, targets = world.rows(context)
                with meter.learning():
                    if kept is not None:
                        kept.add(inputs=inputs, targets=targets)
                        if context:
                            old = kept.sample(BATCH)
                            inputs, targets = inputs + old["inputs"], targets + old["targets"]
                    packed = gates.packed_gates([context] * BATCH) if gates else None
                    lesson(trainer, inputs, targets, 0.003, gates=packed)
                    if protection is not None:
                        protection.pull(0.003)
                if context and done % 100 == 0:
                    meter.score(min(well(world, trainer, place, gates=gates) for place in (0, 1)), done * BATCH)
            if protection is not None and not context:
                found = Importance(trainer)
                for _ in range(64):
                    trainer.rows(world.rows(0)[0])
                    found.observe()
                protection.consolidate(found)
        meter.score(min(well(world, trainer, place, gates=gates) for place in (0, 1)), lessons * BATCH)
        inputs, _ = world.rows(0)
        meter.answer(lambda: trainer.rows(inputs))
        meter.holds(trainer.network)
    return arm


class RuleKeeper:
    """A learner for each rule, told apart only by how well each one does when errors change."""

    def __init__(self, trainer: RowTrainer) -> None:
        self.trainers, self.now, self._watch = [trainer], 0, ChangeDetector(rate=0.02, settle=20)

    @property
    def trainer(self) -> RowTrainer:
        return self.trainers[self.now]

    def learn(self, inputs: array[float], targets: array[float], eta: float) -> None:
        before = self.trainer
        error = lesson(before, inputs, targets, eta)
        usual = self._watch.usual[0]
        if self._watch.observe([error]) is None or error < 2.0 * usual:
            return
        misses = [sum((aim - own) ** 2 for aim, own in zip(targets, trainer.rows(inputs))) / len(targets)
                  for trainer in self.trainers]
        best = min(range(len(misses)), key=misses.__getitem__)
        if misses[best] > 0.5 * error:
            self.trainers.append(self.trainer.on(self.trainer.network.copy()))
            best = len(self.trainers) - 1
        self.now = best


class OneLearner:
    def __init__(self, trainer: RowTrainer) -> None:
        self.trainer = trainer

    def learn(self, inputs: array[float], targets: array[float], eta: float) -> None:
        lesson(self.trainer, inputs, targets, eta)


def returning(keeper: type[OneLearner] | type[RuleKeeper]) -> Arm:
    """The rule turns into its opposite unannounced, and later back. The score is how well it does just after."""
    def arm(meter: Meter, seed: int, lessons: int = 800) -> None:
        world, learned = Rules(seed), keeper(learner((Rules.WIDTH, HIDDEN, 1), seed=seed))
        scores = []
        for phase, context in enumerate((0, 1, 0)):
            for done in range(1, (lessons if phase < 2 else 60) + 1):
                inputs, targets = world.rows(context, told=False)
                with meter.learning():
                    learned.learn(inputs, targets, 0.003)
                if phase == 2 and done % 10 == 0:
                    scores.append(well(world, learned.trainer, context, told=False))
                    meter.score(scores[-1], done * BATCH)
        meter.final = sum(scores) / len(scores)
        inputs, _ = world.rows(0)
        meter.answer(lambda: learned.trainer.rows(inputs))
        meter.holds(*(trainer.network for trainer in getattr(learned, "trainers", [learned.trainer])))
    return arm


BENCHMARKS = {
    "conflict": Benchmark("a rule, then its opposite: the worse of the two afterwards", 0.8, {
        "nothing done about it": conflict("nothing"), "important weights held": conflict("protected"),
        "old examples rehearsed": conflict("rehearsal"), "gates for each rule": conflict("gates")}),
    "returning": Benchmark("rules that change unannounced: the first 60 lessons after the old one is back", 0.8, {
        "one learner": returning(OneLearner), "a learner for each rule found": returning(RuleKeeper)}),
}

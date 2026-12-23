"""What to see alike, and what to tell apart."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn.objectives import Decorrelation, DistanceContrast, Invariance, VarianceFloor

from .harness import Benchmark, learner, lesson

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .harness import Meter

SIZE, CODE, ROWS = 24, 8, 64


class Shapes:
    """Four shapes on random backgrounds. A third of the numbers show the shape, the rest only the background."""

    KINDS = 4

    def __init__(self, seed: int) -> None:
        self._generator, drawn = Random(seed + 500), Random(seed)
        self._shapes = [[drawn.gauss(0, 1) for _ in range(SIZE // 3)] for _ in range(self.KINDS)]

    def view(self, kind: int) -> list[float]:
        return [own + self._generator.gauss(0, 0.3) for own in self._shapes[kind]] + [
            self._generator.gauss(0, 2) for _ in range(SIZE - SIZE // 3)]

    def kinds(self, count: int) -> list[int]:
        return [self._generator.randrange(self.KINDS) for _ in range(count)]


class Lookalikes(Shapes):
    """Scenes of large differences that mean nothing, and one small detail that decides how each turns out."""

    KINDS = 2

    def view(self, kind: int) -> list[float]:
        scene = [self._generator.gauss(0, 1) for _ in range(SIZE)]
        scene[0] = (2 * kind - 1) * 0.3 + self._generator.gauss(0, 0.05)
        return scene


def rows(world: Shapes, kinds: list[int]) -> array[float]:
    return array("f", (value for kind in kinds for value in world.view(kind)))


def judged(meter: Meter, world: Lookalikes | Shapes, code: Callable[..., Any], *, examples: int = 24,
           lessons: int = 400, learned_from: int = 0) -> None:
    """Score how well a few labelled examples teach a simple reader of the code."""
    kinds = world.kinds(examples)
    inputs, unseen = rows(world, kinds), world.kinds(400)
    targets = array("f", (float(kind == other) for kind in kinds for other in range(world.KINDS)))
    codes = array("f", code(inputs))
    reader = learner((CODE, world.KINDS), batch=examples, seed=1, weight_decay=0.01)
    for _ in range(lessons):
        lesson(reader, codes, targets, 0.02)
    answers, correct = reader.rows(array("f", code(rows(world, unseen)))), 0
    for row, kind in enumerate(unseen):
        own = answers[row * world.KINDS:(row + 1) * world.KINDS].tolist()
        correct += own.index(max(own)) == kind
    meter.score(correct / len(unseen), learned_from)


def by(world: type[Lookalikes] | type[Shapes], objectives: Iterable[Callable[[], Any]], pairs: Callable[..., Any], *,
       lessons: int = 1500) -> Callable[..., Any]:
    """An arm that learns its code from pairs of views."""
    def arm(meter: Meter, seed: int) -> None:
        scene, encoder = world(seed), learner((SIZE, 16, CODE), batch=ROWS, seed=seed)
        wanted = [make() for make in objectives]
        for done in range(1, lessons + 1 if wanted else 1):
            buffers: dict[str, Any]
            inputs, buffers = pairs(scene)
            with meter.learning():
                rates = array("f", encoder.rows(inputs))
                view = memoryview(rates).cast("B").cast("f", (ROWS, CODE))
                signals = encoder.signals
                for objective in wanted:
                    objective.add(view, signals, **buffers)
                encoder.backward(signals)
                encoder.step(0.003)
            if done % 500 == 0:
                judged(meter, scene, encoder.rows, learned_from=done * ROWS)
        if not wanted:
            judged(meter, scene, encoder.rows)
        inputs, _ = pairs(scene)
        meter.answer(lambda: encoder.rows(inputs))
        meter.holds(encoder.network)
    return arm


def same_shape(world: Shapes) -> tuple[array[float], dict[str, Any]]:
    """Two views of each shape, which differ in their backgrounds."""
    kinds = world.kinds(ROWS // 2)
    return rows(world, kinds) + rows(world, kinds), {}


def shifted(world: Lookalikes) -> tuple[array[float], dict[str, Any]]:
    """Two views of each scene, the same but for a little noise."""
    first = rows(world, world.kinds(ROWS // 2))
    generator = world._generator
    return first + array("f", (value + generator.gauss(0, 0.3) for value in first)), {}


def outcomes(world: Lookalikes) -> tuple[array[float], dict[str, array[float]]]:
    """Scenes in pairs, and whether the two turned out alike."""
    kinds = world.kinds(ROWS)
    half = ROWS // 2
    alike = array("f", (float(one == other) for one, other in zip(kinds[:half], kinds[half:])))
    return rows(world, kinds), dict(alike=alike)


SPREAD = [lambda: VarianceFloor(), lambda: Decorrelation(0.2)]
BENCHMARKS = {
    "backgrounds": Benchmark("four shapes on random backgrounds, from 24 labelled examples", 0.9, {
        "random code": by(Shapes, [], same_shape),
        "views of one thing look alike": by(Shapes, [Invariance, *SPREAD], same_shape)}),
    "lookalikes": Benchmark("scenes alike but for a detail that matters, from 24 labelled examples", 0.9, {
        "random code": by(Lookalikes, [], shifted),
        "alike if they look alike": by(Lookalikes, [Invariance, *SPREAD], shifted),
        "alike if they turn out alike": by(Lookalikes, [lambda: DistanceContrast(margin=2.0)], outcomes)}),
}

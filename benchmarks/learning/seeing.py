"""What to see alike, and what to tell apart."""

from array import array
from random import Random

from elisa_latent_equilibrium.objectives import Decorrelation, DistanceContrast, Invariance, VarianceFloor

from .harness import Benchmark, learner, lesson

SIZE, CODE, ROWS = 24, 8, 64


class Shapes:
    """Four shapes on random backgrounds. A third of the numbers show the shape, the rest only the background."""

    KINDS = 4

    def __init__(self, seed):
        self._generator, drawn = Random(seed + 500), Random(seed)
        self._shapes = [[drawn.gauss(0, 1) for _ in range(SIZE // 3)] for _ in range(self.KINDS)]

    def view(self, kind):
        return [own + self._generator.gauss(0, 0.3) for own in self._shapes[kind]] + [
            self._generator.gauss(0, 2) for _ in range(SIZE - SIZE // 3)]

    def kinds(self, count):
        return [self._generator.randrange(self.KINDS) for _ in range(count)]


class Lookalikes(Shapes):
    """Scenes of large differences that mean nothing, and one small detail that decides how each turns out."""

    KINDS = 2

    def view(self, kind):
        scene = [self._generator.gauss(0, 1) for _ in range(SIZE)]
        scene[0] = (2 * kind - 1) * 0.3 + self._generator.gauss(0, 0.05)
        return scene


def rows(world, kinds):
    return array("f", (value for kind in kinds for value in world.view(kind)))


def judged(meter, world, code, *, examples=24, lessons=400, learned_from=0):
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


def by(world, objectives, pairs, *, lessons=1500):
    """An arm that learns its code from pairs of views."""
    def arm(meter, seed):
        scene, encoder = world(seed), learner((SIZE, 16, CODE), batch=ROWS, seed=seed)
        wanted = [make() for make in objectives]
        for done in range(1, lessons + 1 if wanted else 1):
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


def same_shape(world):
    """Two views of each shape, which differ in their backgrounds."""
    kinds = world.kinds(ROWS // 2)
    return rows(world, kinds) + rows(world, kinds), {}


def shifted(world):
    """Two views of each scene, the same but for a little noise."""
    first = rows(world, world.kinds(ROWS // 2))
    generator = world._generator
    return first + array("f", (value + generator.gauss(0, 0.3) for value in first)), {}


def outcomes(world):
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

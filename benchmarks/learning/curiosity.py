"""What to practise, when some of it cannot be learned."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn.exploration import LearningProgress

from .harness import Benchmark, explained, learner, lesson, random_function

if TYPE_CHECKING:
    from collections.abc import Callable

    from .harness import Arm, Meter

INPUTS, BATCH = 3, 32
LEARNABLE, ROOMS = range(4), 8


class Rooms:
    """Four rooms hold something to learn, two nothing that is not known at once, and two only noise."""

    def __init__(self, seed: int) -> None:
        self._generator = Random(seed)
        self._rules = [random_function(INPUTS, 10 * seed + room, hidden=2 + 3 * room) for room in LEARNABLE]

    def rows(self, room: int, count: int = BATCH) -> tuple[array[float], array[float]]:
        inputs = array("f", (self._generator.gauss(0, 1) for _ in range(count * INPUTS)))
        if room in LEARNABLE:
            return inputs, array("f", (self._rules[room](inputs[row:row + INPUTS])
                                       for row in range(0, len(inputs), INPUTS)))
        spread = 3.0 if room >= 6 else 0.0
        return inputs, array("f", (self._generator.gauss(0, spread) for _ in range(count)))


def evenly(progress: LearningProgress, errors: list[float]) -> list[float]:
    return [1.0] * ROOMS


def by_error(progress: LearningProgress, errors: list[float]) -> list[float]:
    return [error + 1e-3 for error in errors]


def by_progress(progress: LearningProgress, errors: list[float]) -> list[float]:
    """Where errors fall, or little is known yet, and now and then anywhere."""
    made = [progress.progress(room) if progress.count(room) >= 20 else 1.0 for room in range(ROOMS)]
    return [value + 0.02 * max(max(made), 1e-3) for value in made]


def practise(interest: Callable[..., Any]) -> Arm:
    def arm(meter: Meter, seed: int, lessons: int = 2400) -> None:
        world, generator = Rooms(seed), Random(seed)
        learners = [learner((INPUTS, 24, 1), seed=seed + room) for room in range(ROOMS)]
        progress, errors = LearningProgress(quick=0.1, slow=0.02, confidence=2.0), [1.0] * ROOMS
        for done in range(1, lessons + 1):
            room = generator.choices(range(ROOMS), interest(progress, errors))[0]
            inputs, targets = world.rows(room)
            with meter.learning():
                error = lesson(learners[room], inputs, targets, 0.01)
                errors[room] += 0.1 * (error - errors[room])
                progress.observe(error, room)
            if done % 200 == 0:
                scores = []
                for place in LEARNABLE:
                    inputs, targets = world.rows(place, 128)
                    scores.append(explained(learners[place].rows(inputs), targets))
                meter.score(min(scores), done * BATCH)
        inputs, _ = world.rows(0)
        meter.answer(lambda: learners[0].rows(inputs))
        meter.holds(*(own.network for own in learners))
    return arm


BENCHMARKS = {
    "noisy-rooms": Benchmark("four rooms to learn among two dull and two noisy ones: the worst of the four", 0.95, {
        "every room alike": practise(evenly), "where errors are greatest": practise(by_error),
        "where errors are falling": practise(by_progress)}),
}

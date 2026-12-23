"""Seeing with poor eyes: what is out of sight, and what cannot be trusted."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING

from elisa_learn.estimation import KalmanFilter
from elisa_learn.hierarchy import PredictiveHierarchy
from elisa_learn.models import WorldModel

from .harness import Benchmark, explained

if TYPE_CHECKING:
    from .harness import Arm, Meter

BLURRED = 0.03


class Ball:
    """Something that rolls back and forth between two walls, seen through a blur."""

    def __init__(self, seed: int) -> None:
        self._generator = Random(seed)

    def path(self, steps: int) -> tuple[list[float], list[float]]:
        generator = self._generator
        place, pace, places = generator.uniform(-1, 1), generator.choice((-1, 1)) * generator.uniform(0.1, 0.25), []
        for _ in range(steps):
            places.append(place)
            place += pace
            if abs(place) > 1.0:
                place, pace = (2.0 if place > 0 else -2.0) - place, -pace
        return places, [own + generator.gauss(0, BLURRED) for own in places]


def follow(meter: Meter, world: Ball, estimator: LastSeen | StraightOn | WorldModel, interactions: int, *,
           paths: int = 60, seen: int = 8, hidden: int = 6) -> None:
    """Score how well an estimator says where a ball is after it has gone out of sight."""
    guesses, truth = [], []
    for _ in range(paths):
        places, sights = world.path(seen + hidden)
        estimator.reset()
        for step, sight in enumerate(sights):
            if step:
                estimator.predict(0)
            if step >= seen:
                guesses.append(estimator.belief().mean[0])
                truth.append(places[step])
            estimator.correct([sight] if step < seen else None)
    meter.score(explained(guesses, truth), interactions)


class LastSeen:
    def reset(self) -> None:
        self._place = [0.0]

    def predict(self, action: int) -> None:
        pass

    def correct(self, observation: list[float] | None) -> None:
        self._place = observation or self._place

    def belief(self) -> Place:
        return Place(self._place)


class Place:
    def __init__(self, mean: list[float]) -> None:
        self.mean = mean


class StraightOn(KalmanFilter):
    """The best filter for something that nothing stops."""

    def __init__(self) -> None:
        super().__init__([[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]], mean=[0.0, 0.0],
                         covariance=[[1.0, 0.0], [0.0, 0.05]], noise=[[1e-5, 0.0], [0.0, 1e-5]],
                         observation_noise=[[BLURRED ** 2]])

    def predict(self, action: int | None = None, dt: float = 1.0) -> None:
        super().predict(None, dt)


def watching(make: type[LastSeen] | type[StraightOn]) -> Arm:
    def arm(meter: Meter, seed: int) -> None:
        estimator = make()
        follow(meter, Ball(seed + 100), estimator, 0)
        meter.answer(lambda: estimator.predict(0))
    return arm


def learning_to_watch(meter: Meter, seed: int, batch: int = 32, steps: int = 20, blocks: int = 2000) -> None:
    world, unseen = Ball(seed), Ball(seed + 100)
    model = WorldModel(1, actions=1, state=16, hidden=(48,), batch=batch, withhold=0.4, seed=seed)
    lessons = []
    for _ in range(100):
        sights = [world.path(steps)[1] for _ in range(batch)]
        lessons.append([array("f", (path[step] for path in sights)) for step in range(steps)])
    taken = model.actions.encode([0] * ((steps - 1) * batch))
    for block in range(1, blocks + 1):
        with meter.learning():
            model.learn(lessons[block % 100], taken, eta=0.003)
        if block % 500 == 0:
            follow(meter, unseen, model, min(block, 100) * batch * steps)
    meter.answer(lambda: model.predict(0))
    meter.holds(model.network)


SENSORS, CAUSES, BLUR = 12, 2, (0.2, 3.0)


class Sensors:
    """Twelve sensors that each show a mix of two things, half of them through a blur that hides nearly all of it."""

    def __init__(self, seed: int) -> None:
        drawn, self._generator = Random(seed), Random(seed + 1)
        self._mix = [[drawn.gauss(0, 1) for _ in range(CAUSES)] for _ in range(SENSORS)]

    def rows(self, count: int = 64) -> tuple[array[float], array[float]]:
        generator, clean, shown = self._generator, array("f"), array("f")
        for _ in range(count):
            causes = [generator.gauss(0, 1) for _ in range(CAUSES)]
            for sensor, weights in enumerate(self._mix):
                clean.append(sum(weight * cause for weight, cause in zip(weights, causes)))
                shown.append(clean[-1] + generator.gauss(0, BLUR[sensor % 2]))
        return clean, shown


def sensors(spread_rate: float) -> Arm:
    def arm(meter: Meter, seed: int, lessons: int = 1500) -> None:
        world, hierarchy = Sensors(seed), PredictiveHierarchy((SENSORS, CAUSES), seed=seed)
        unseen, sights = world.rows(400)
        for done in range(1, lessons + 1):
            _, shown = world.rows()
            with meter.learning():
                hierarchy.see(shown)
                hierarchy.learn(0.05, spread_rate=spread_rate)
            if done % 300 == 0:
                guesses = hierarchy.predict(hierarchy.see(sights), 1).cast("B").cast("f")
                meter.score(explained(guesses, unseen), done * 64)
        one = sights[:SENSORS]
        meter.answer(lambda: hierarchy.see(one))
        meter.memory = sum(len(part) * part.itemsize for level in hierarchy._levels for part in level.values())
    return arm


BENCHMARKS = {
    "out-of-sight": Benchmark("where a ball between two walls is while it cannot be seen", 0.9, {
        "where it was last seen": watching(LastSeen), "straight on (Kalman filter)": watching(StraightOn),
        "learned world model": learning_to_watch}),
    "poor-sensors": Benchmark("what twelve sensors would show if half of them were not blurred", 0.9, {
        "all trusted alike": sensors(0.0), "trusted as they deserve": sensors(0.05)}),
}

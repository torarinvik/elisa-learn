"""Routes to a goal where the caller's own methods say what to try, or where it leads."""

from __future__ import annotations

from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import MultilayerGLE
from elisa_learn.models import GoalController, PredictiveEncoder

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Numbers
    from elisa_learn.models._buffers import ActionRows, Proposals

CODE, ACTIONS = 2, 3


class Foreseeing(PredictiveEncoder):
    """Says where actions lead just as its network does."""

    def predict(self, codes: Numbers, actions: ActionRows) -> memoryview[float]:
        return super().predict(codes, actions)


class Proposing(PredictiveEncoder):
    """Proposes just what its network does."""

    def propose(self, codes: Numbers, later: Numbers, count: int) -> Proposals:
        return super().propose(codes, later, count)


class Both(Foreseeing, Proposing):
    pass


def network(*widths: int, seed: int) -> MultilayerGLE:
    return MultilayerGLE.from_widths(1, widths, seed=seed)


def encoder(kind: type[PredictiveEncoder], seed: int, *, vectors: bool = False) -> PredictiveEncoder:
    width = 2 if vectors else ACTIONS
    outputs = 3 * (1 + 2 * width) if vectors else width
    options: dict[str, Any] = {"action_width": width, "guesses": 3} if vectors else {"actions": width}
    return kind(network(3, CODE, seed=seed), forward=network(CODE + width, 8, CODE, seed=seed + 1), dt=1.0, tau_m=1.0, tau_r=1.0,
                inverse=network(2 * CODE, 8, outputs, seed=seed + 2), **options)


class Line:
    """A place on a line, from which one goes left, stays or goes right."""

    def __init__(self, **methods: Callable[..., Any]) -> None:
        self.encoder = PredictiveEncoder(network(1, 1, seed=1), forward=network(4, 1, seed=2), inverse=network(2, 3, seed=3),
                                         actions=3, dt=1.0, tau_m=1.0, tau_r=1.0)
        for name, method in {"predict": self.led, "propose": self.tried, **methods}.items():
            setattr(self.encoder, name, method)

    @staticmethod
    def led(codes: Numbers, actions: Any) -> list[float]:  # noqa: ANN401 - indices, as predict() takes them
        return [code + action - 1 for code, action in zip(codes, actions)]  # type: ignore[operator]  # flat numbers

    @staticmethod
    def tried(codes: Numbers, later: Numbers, _: int) -> list[list[int]]:
        return [[2 if code < goal else 0] for code, goal in zip(codes, later)]  # type: ignore[operator]  # and here

    def route(self, goal: float, **options: Any) -> Any:  # noqa: ANN401 - as route() takes and gives them
        return GoalController(self.encoder).route([0.0], [goal], **options)


class OwnMethodsTest(unittest.TestCase):
    def test_methods_that_say_the_same_find_the_same_routes(self) -> None:
        generator, went = Random(5), 0
        for case in range(30):
            vectors = case % 2 == 1
            plain, *others = (encoder(kind, 3 * case, vectors=vectors) for kind in (PredictiveEncoder, Foreseeing, Proposing, Both))
            code, goal = ([generator.uniform(-1, 1) for _ in range(CODE)] for _ in range(2))
            settings = {"proposals": generator.randint(1, 5), "width": generator.randint(1, 4)}
            steps = generator.randint(0, 6)
            wanted = GoalController(plain, **settings).route(code, goal, steps=steps)
            went += len(wanted.actions)
            for other in others:
                with self.subTest(case=case, kind=type(other).__name__):
                    self.assertEqual(GoalController(other, **settings).route(code, goal, steps=steps), wanted)
        self.assertGreater(went, 20)

    def test_a_method_put_on_one_encoder_is_asked(self) -> None:
        self.assertEqual(Line().route(3.0, steps=5), ([2, 2, 2], [(1.0,), (2.0,), (3.0,)], 0.0))
        self.assertEqual(Line().route(-2.0, steps=5).actions, [0, 0])

    def test_what_a_controller_asks_may_change_later(self) -> None:
        kept = encoder(PredictiveEncoder, 1)
        controller = GoalController(kept)
        controller.route([0.0, 0.0], [1.0, 1.0], steps=2)

        def nowhere(codes: Numbers, actions: ActionRows) -> memoryview[float]:  # noqa: ARG001 - as predict() takes them
            return memoryview(b"")  # type: ignore[return-value]

        kept.predict = nowhere  # type: ignore[method-assign]
        with self.assertRaises(ValueError):
            controller.route([0.0, 0.0], [1.0, 1.0], steps=2)

    def test_answers_of_a_models_own_network_count_too(self) -> None:
        kept = encoder(PredictiveEncoder, 1)
        assert kept.forward is not None
        asked, rows = [], kept.forward.rows

        def watched(*given: Any, **options: Any) -> memoryview[float]:
            asked.append(len(given[0]))
            return rows(*given, **options)

        wanted = GoalController(kept).route([0.0, 0.0], [1.0, 1.0], steps=2)
        kept.forward.rows = watched  # type: ignore[method-assign]
        self.assertEqual(GoalController(kept).route([0.0, 0.0], [1.0, 1.0], steps=2), wanted)
        self.assertTrue(asked)

    def test_a_route_may_be_longer_than_the_first_room_for_it(self) -> None:
        self.assertEqual(Line().route(100.0, steps=10**9).actions, [2] * 100)

    def test_nothing_to_try_ends_the_search(self) -> None:
        def until_two(codes: Numbers, _: Numbers, __: int) -> list[list[int]]:
            return [[2] if code < 2 else [] for code in codes]  # type: ignore[operator]  # flat numbers

        self.assertEqual(Line(propose=until_two).route(5.0, steps=9), ([2, 2], [(1.0,), (2.0,)], 3.0))

    def test_what_does_not_fit_is_refused(self) -> None:
        for name, answer, error in (("propose", [], ValueError), ("propose", [[1, 1, 1, 1]], ValueError), ("propose", [[3]], ValueError),
                                    ("propose", [[-1]], ValueError), ("predict", [1.0, 2.0], ValueError),
                                    ("predict", [float("nan")], RuntimeError)):
            with self.subTest(name=name, answer=answer), self.assertRaises(error):
                def said(*_: object, answer: object = answer) -> object:
                    return answer

                Line(**{name: said}).route(3.0, steps=2)

    def test_what_a_method_raises_ends_the_search(self) -> None:
        def interrupted(*_: object) -> None:
            raise KeyboardInterrupt

        for name in ("predict", "propose"):
            with self.subTest(name=name), self.assertRaises(KeyboardInterrupt):
                Line(**{name: interrupted}).route(3.0, steps=2)


if __name__ == "__main__":
    unittest.main()

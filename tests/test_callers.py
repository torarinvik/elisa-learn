"""What a caller overrides, sets or writes counts, or it is refused with a message. It is never ignored."""

from __future__ import annotations

import ast
import copy
import importlib
import json
import pickle
import unittest
from array import array
from pathlib import Path
from typing import TYPE_CHECKING, Any

from elisa_learn import (GLEPopulation, MultilayerGLE, OutcomeSuccessor, SignalTrainer, SuccessorEvent, SuccessorPredictor,
                         available_devices, reduce_on_plateau)
from elisa_learn._callers import Closed
from elisa_learn.estimation import CategoricalFilter, ChangeDetector, NoiseEstimate
from elisa_learn.experts import ExpertNetwork, SpecialisingExperts
from elisa_learn.exploration import (UCB, Bandit, HorizonChooser, IntrinsicReward, LearningProgress, ThompsonSampling,
                                     Tuner)
from elisa_learn.models import BeliefPlanner, GoalController, PredictiveEncoder, WorldModel
from elisa_learn.objectives import Objectives, SquaredError, teach
from elisa_learn.plasticity import Controls, LearnedPlasticity, PlasticityRegulator, Protection

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SOURCES = Path(importlib.import_module("elisa_learn").__file__ or "").parent
# Where a class keeps what the library works on: a number that stands for it there, or arrays that the library reads as they are.
NATIVE = ("_cells", "_state", "_memory", "_correction", "_mixture", "_belief")


def parsed() -> Iterator[tuple[str, ast.Module]]:
    """Every module that this part of the package is made of, by its name. The learners on a GPU have tests of their own."""
    for path in sorted(SOURCES.rglob("*.py")):
        name = ".".join(("elisa_learn", *path.relative_to(SOURCES).with_suffix("").parts))
        if "_gpu_training" not in name:
            yield name, ast.parse(path.read_text(encoding="utf-8"))


def assigned(node: ast.ClassDef) -> set[str]:
    """The attributes that a class assigns on itself."""
    return {found.attr for found in ast.walk(node) if isinstance(found, ast.Attribute) and isinstance(found.ctx, ast.Store)
            and isinstance(found.value, ast.Name) and found.value.id == "self"}


def handles() -> Iterator[tuple[type, set[str]]]:
    """The public classes whose state the library works on, and the public attributes that they assign."""
    for name, module in parsed():
        for node in module.body:
            if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
                continue
            source, own = ast.unparse(node), assigned(node)
            native = any(call in source for call in ("quick(", "_cpu_backend()", "self._call("))
            if "Handle(" in source or native and not own.isdisjoint(NATIVE):
                yield getattr(importlib.import_module(name), node.name), {attribute for attribute in own if attribute[0] != "_"}


def with_own(kind: type, *names: str) -> type:
    """A class like `kind` with methods of its own by these names, which only pass the call on."""
    def passing(name: str) -> Callable[..., object]:
        def method(self: object, *arguments: object, **options: object) -> object:
            return getattr(super(own, self), name)(*arguments, **options)
        return method

    own = type(f"Own{kind.__name__}", (kind,), {name: passing(name) for name in names})
    return own


def network(*widths: int, seed: int = 1) -> MultilayerGLE:
    return MultilayerGLE.from_widths(1, widths, seed=seed)


def world(**settings: Any) -> WorldModel:  # noqa: ANN401 - settings of several types
    return WorldModel(2, actions=3, state=2, hidden=(4,), batch=1, **settings)


class Learner:
    """As much of an ActorCritic as a HorizonChooser needs."""

    def __init__(self) -> None:
        self.critic_mix = {"near": 1.0, "far": 0.0}

    def set_critic_mix(self, weights: dict[str, float]) -> None:
        self.critic_mix = weights


class OwnMethodsTest(unittest.TestCase):
    def test_records_of_progress_are_the_librarys(self) -> None:
        for name in ("observe", "verdict"):
            own = with_own(LearningProgress, name)()
            for made in (lambda own=own: PlasticityRegulator(low=0.1, progress=own),
                         lambda own=own: LearnedPlasticity(progress=own),
                         lambda own=own: IntrinsicReward(learning=1.0, progress=own)):
                with self.subTest(name), self.assertRaisesRegex(TypeError, name):
                    made()
        regulator = PlasticityRegulator(low=0.1)
        with self.assertRaisesRegex(TypeError, "LearningProgress"):
            regulator.progress = object()  # type: ignore[assignment]
        regulator.progress = shared = LearningProgress()
        regulator.observe(1.0, "a")
        self.assertEqual(shared.count("a"), 1)

    def test_a_method_put_on_one_record_counts_as_its_own(self) -> None:
        progress = LearningProgress()
        progress.verdict = progress.verdict  # type: ignore[method-assign]
        with self.assertRaisesRegex(TypeError, "verdict"):
            PlasticityRegulator(low=0.1, progress=progress)

    def test_learners_go_by_a_records_own_numbers(self) -> None:
        class Known(LearningProgress):
            """Has seen enough of every context but "new", where errors have come to stay at a half."""

            def progress(self, key: object = None) -> float:
                return 2.0 if key == "new" else 0.0

            def error(self, key: object = None) -> float:
                return 0.5

            def noise(self, key: object = None) -> float:
                return 0.0

            def count(self, key: object = None) -> int:
                return 1000

        known = Known()
        self.assertEqual([known.verdict(key, low=low) for key, low in (("new", 1.0), ("a", 1.0), ("a", 0.1))], ["learn", "preserve", "doubt"])
        regulator = PlasticityRegulator(low=1.0, preserve=0.0, speed=1.0, progress=known)
        self.assertEqual((regulator.observe(9.0, "new"), regulator.observe(9.0, "a"), regulator.verdict("a")), (1.0, 0.0, "preserve"))
        shares = array("d", bytes(16))
        regulator.observe_into([9.0, 9.0], shares, "a")
        self.assertEqual(shares.tolist(), [0.0, 0.0])
        curious = IntrinsicReward(learning=1.0, transfer=10.0, progress=known)
        self.assertEqual((curious.reward("new", error=1.0), curious.reward("a", error=1.0)), (2.0, 20.0))
        self.assertEqual(LearnedPlasticity(progress=known).decide("new")._situation.tolist(), [1.0, 1.0, 4.0, 0.0])

    def test_a_records_own_methods_that_say_the_same_change_nothing(self) -> None:
        plain, own = LearningProgress(quick=0.3, slow=0.05), with_own(LearningProgress, "progress", "error", "noise", "count")(quick=0.3, slow=0.05)
        learners = [(PlasticityRegulator(low=0.1, progress=record), IntrinsicReward(learning=1.0, transfer=0.5, novelty=0.1, progress=record),
                     LearnedPlasticity(progress=record, seed=3)) for record in (plain, own)]
        for step in range(200):
            key, found = step % 3, []
            for regulator, curious, learned in learners:
                share = learned.choose(key)
                learned.report(share * (step % 5 - 2))
                found.append((share, regulator.observe(1.0 / (1 + step), key), curious.reward(key, error=2.0 / (1 + step)), regulator.verdict(key)))
            self.assertEqual(found[0], found[1])
        shares = [array("d", bytes(8 * 100)) for _ in learners]
        for (regulator, _, _), output in zip(learners, shares):
            regulator.observe_into([1.0 / (1 + step) if step % 7 else 0.05 for step in range(100)], output, 0)
        self.assertEqual(shares[0], shares[1])

    def test_what_a_records_own_method_raises_comes_back(self) -> None:
        class Broken(LearningProgress):
            def progress(self, key: object = None) -> float:
                raise KeyError(key)

        regulator = PlasticityRegulator(low=0.1, progress=Broken())
        with self.assertRaises(KeyError):
            regulator.observe(1.0, "a")
        self.assertEqual((regulator.progress.count("a"), regulator.share("a")), (1, 1.0))

        class Learning(LearningProgress):
            def progress(self, key: object = None) -> float:
                return self.observe(1.0, key)

        with self.assertRaisesRegex(RuntimeError, "while"):
            Learning().verdict(low=0.1)

    def test_a_regulator_refuses_a_verdict_of_its_own(self) -> None:
        with self.assertRaisesRegex(TypeError, "verdict"):
            with_own(PlasticityRegulator, "verdict")(low=0.1)

    def test_bandits_take_a_rule_of_ones_own_in_choose(self) -> None:
        for kind in (Bandit, UCB, ThompsonSampling):
            with self.assertRaisesRegex(TypeError, "_score.*choose"):
                with_own(kind, "_score")
        plain = Bandit(1)
        plain.learn(0, 1.0)
        with self.assertRaisesRegex(NotImplementedError, "choose"):
            plain.choose()
        with self.assertRaisesRegex(TypeError, "mean"):
            with_own(UCB, "mean")(2).best()

    def test_a_tuner_asks_a_bandit_of_ones_own_and_a_chooser_of_horizons_refuses_it(self) -> None:
        class Last(UCB):
            def choose(self, context: object = None, **_: object) -> int:
                return self.arms - 1

        self.assertEqual(Tuner({"a": 1, "b": 2}, Last(2)).choose(), ("b", 2))
        with self.assertRaisesRegex(TypeError, "choose.*Tuner"):
            HorizonChooser(Learner(), bandit=Last(2))  # type: ignore[arg-type]
        HorizonChooser(Learner(), bandit=UCB(2))  # type: ignore[arg-type]

    def test_smoothing_refuses_steps_of_ones_own(self) -> None:
        tables = [[0.9, 0.1], [0.1, 0.9]], [[0.8, 0.2], [0.2, 0.8]]
        for name in ("reset", "predict", "correct", "weigh"):
            own = with_own(CategoricalFilter, name)(*tables)
            own.predict()
            if name == "weigh":
                with self.assertRaisesRegex(TypeError, "weigh.*chances"):
                    own.correct(1)
            else:
                own.correct(1)
            with self.assertRaisesRegex(TypeError, name):
                own.smooth([0, 1])
            with self.assertRaisesRegex(TypeError, name):
                own.smooth_into(array("I", (1, 2)), array("d", bytes(32)))

    def test_planners_and_controllers_refuse_what_their_search_would_not_ask(self) -> None:
        planner = with_own(BeliefPlanner, "scores")([world()])
        with self.assertRaisesRegex(TypeError, "scores.*score"):
            planner.plan(2)

        def encoder(kind: type) -> PredictiveEncoder:
            return kind(network(2, 3), dt=1.0, tau_m=1.0, tau_r=1.0, forward=network(5, 3), inverse=network(6, 2), actions=2)

        with self.assertRaisesRegex(TypeError, "propose"):
            GoalController(encoder(with_own(PredictiveEncoder, "infer")))
        # What the search asks may be the caller's own.
        for name in ("predict", "propose"):
            GoalController(encoder(with_own(PredictiveEncoder, name)))

    def test_teaching_refuses_ways_of_ones_own_into_a_network(self) -> None:
        taught = network(2, 1)
        teach(taught, [[1.0, 2.0]], SquaredError(), eta=0.1, dt=1.0, tau_m=1.0, tau_r=1.0, targets=[1.0])
        taught.run = taught.run  # type: ignore[method-assign]
        with self.assertRaisesRegex(TypeError, "own run"):
            teach(taught, [[1.0, 2.0]], SquaredError(), eta=0.1, dt=1.0, tau_m=1.0, tau_r=1.0, targets=[1.0])
        events = [[SuccessorEvent((0.0,))], [SuccessorEvent((1.0,))]]
        for name in ("train_blocks", "keep_replay"):
            predictor = with_own(SuccessorPredictor, name)(1, 2, (3,), 2, 2, dt=1.0, tau_m=1.0, tau_r=1.0)
            with self.assertRaisesRegex(TypeError, name):
                OutcomeSuccessor(predictor, events)

    def test_a_mixture_learns_by_its_own_steps(self) -> None:
        called = []

        class Watched(ExpertNetwork):
            def backward(self, *arguments: Any, **options: Any) -> Any:  # noqa: ANN401
                called.append("backward")
                return super().backward(*arguments, **options)

            def step(self, eta: float) -> None:
                called.append("step")
                super().step(eta)

        def mixture(kind: type) -> ExpertNetwork:
            return kind([network(2, 1), network(2, 1, seed=2)], network(2, 2, seed=3))

        answers = []
        for kind in (Watched, ExpertNetwork):
            learner = mixture(kind)
            for _ in range(3):
                learner.rows([1.0, 2.0], explore=True)
                learner.signals[:] = array("f", (1.0,))
                learner.learn(0.1, rewards=[0.5])
            answers.append(list(learner.rows([1.0, 2.0])))
        self.assertEqual(called, ["backward", "step"] * 3)
        self.assertAlmostEqual(answers[0][0], answers[1][0], places=6)
        for made in (lambda: ExpertNetwork([mixture(Watched)], network(2, 1)), lambda: SpecialisingExperts(mixture(Watched))):
            with self.assertRaisesRegex(TypeError, "backward, step"):
                made()

    def test_a_trial_keeps_the_kind_of_protection(self) -> None:
        trainer = SignalTrainer(network(2, 1), dt=1.0, tau_m=1.0, tau_r=1.0)
        own = with_own(Protection, "pull")(trainer)
        own.note = "kept"
        trial = Controls(trainer, learning_rate=0.1, protection=own).trial()
        self.assertIs(type(trial.protection), type(own))
        self.assertEqual(trial.protection.note, "kept")  # type: ignore[union-attr]
        self.assertIsNot(trial.protection._handle, own._handle)  # type: ignore[union-attr]


class EveryHandleTest(unittest.TestCase):
    """These read the sources, so they also see the classes that come later."""

    def test_no_handle_takes_an_attribute_that_it_does_not_have(self) -> None:
        found = dict(handles())
        self.assertLessEqual({UCB.__base__, WorldModel, IntrinsicReward, Protection}, found.keys())
        for kind, attributes in found.items():
            with self.subTest(kind.__name__):
                self.assertTrue(issubclass(kind, Closed), "make it a Closed class, or assigning an unknown attribute is ignored")
                empty = kind.__new__(kind)
                with self.assertRaisesRegex(AttributeError, "no such_setting to set"):
                    empty.such_setting = 1
                for name in attributes:
                    self.assertTrue(name in kind._settable or hasattr(kind, name), f"name {name} in the body of the class")

    def test_a_class_of_the_callers_own_takes_any_attribute(self) -> None:
        own = with_own(LearningProgress, "observe")()
        own.note = "kept"
        self.assertEqual(own.note, "kept")

    def test_refusals_name_methods_that_there_are(self) -> None:
        checked = 0
        for name, module in parsed():
            for node in ast.walk(module):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("refuse_own", "own_methods")
                        and isinstance(node.args[1], ast.Name) and node.args[1].id[0].isupper()):
                    source = importlib.import_module(name)
                    kind, listed = getattr(source, node.args[1].id), node.args[2]
                    names = getattr(source, listed.id) if isinstance(listed, ast.Name) else ast.literal_eval(listed)
                    for method in names:
                        checked += 1
                        self.assertTrue(callable(getattr(kind, method, None)), f"{name}: {kind.__name__}.{method}")
        self.assertGreater(checked, 30)


class SettingsTest(unittest.TestCase):
    def test_a_plateau_schedule_goes_by_changed_settings(self) -> None:
        schedule = reduce_on_plateau(1.0, 0.5, 3, min_delta=0.1)
        self.assertEqual((schedule.factor, schedule.patience, schedule.floor, schedule.min_delta), (0.5, 3, 0.0, 0.1))
        schedule.observe(1.0)
        schedule.factor, schedule.patience, schedule.floor, schedule.min_delta = 0.1, 1, 0.05, 0.0
        self.assertEqual(schedule.best, 1.0)
        schedule.observe(1.0)
        self.assertAlmostEqual(schedule.eta, 0.1)
        schedule.observe(1.0)
        self.assertEqual(schedule.eta, 0.05)
        schedule.eta = 2.0
        self.assertEqual(schedule(9), 2.0)
        for name, value in (("factor", 1.5), ("patience", 0), ("floor", float("nan")), ("min_delta", -1.0)):
            before = repr(schedule)
            with self.subTest(name), self.assertRaises(ValueError):
                setattr(schedule, name, value)
            self.assertEqual(repr(schedule), before)

    def test_a_world_model_goes_by_changed_settings(self) -> None:
        model, reference = world(withhold=0.9), world(withhold=0.0)
        model.withhold = 0.0
        block = [0.1 * (step % 7) for step in range(18)]
        for _ in range(3):
            self.assertEqual(model.learn(block, [0, 1, 2, 0] * 2, eta=0.01), reference.learn(block, [0, 1, 2, 0] * 2, eta=0.01))
        model.floor = 0.5
        model.correct([0.0, 0.0])
        self.assertEqual(model.belief().variance, (0.5, 0.5))
        for name, value in (("withhold", 1.0), ("floor", 0.0), ("floor", float("inf"))):
            with self.subTest(name), self.assertRaises(ValueError):
                setattr(model, name, value)
        self.assertEqual((model.floor, model.withhold, model.timed), (0.5, 0.0, False))
        for name in ("network", "timed"):
            with self.subTest(name), self.assertRaises(AttributeError):
                setattr(model, name, getattr(model, name))
        self.assertEqual(copy.deepcopy(model).floor, 0.5)
        self.assertEqual(pickle.loads(pickle.dumps(model)).belief(), model.belief())

    def test_sources_of_curiosity_can_be_turned_off(self) -> None:
        curious = IntrinsicReward(novelty=1.0, learning=2.0)
        self.assertEqual(curious.reward("a"), 1.0)
        curious.weigh(novelty=0.0)
        self.assertEqual(curious.reward("a"), 0.0)
        self.assertEqual((curious.weights["learning"], curious.totals["novelty"]), (2.0, 1.0))
        for weights in ({}, {"fame": 1.0}, {"novelty": float("inf")}):
            with self.subTest(weights), self.assertRaises(ValueError):
                curious.weigh(**weights)

    def test_what_the_library_keeps_to_itself_can_be_neither_read_nor_set(self) -> None:
        for holder in (HorizonChooser(Learner()), LearnedPlasticity()):  # type: ignore[arg-type]
            with self.assertRaisesRegex(AttributeError, "tuner is gone"):
                holder.tuner = None  # type: ignore[assignment]
            with self.assertRaisesRegex(AttributeError, "tuner is gone"):
                holder.tuner  # noqa: B018 - reading it is what raises


class HeldOutFramesTest(unittest.TestCase):
    """What a caller's code writes into held-out frames between two passes is what the next pass is judged on."""

    def judged(self, device: str, *, many: bool, listed: bool, changing: str | None) -> list[object]:
        networks: Any = (GLEPopulation.from_widths(2, 1, (2, 1), seed=4, device=device) if many
                         else MultilayerGLE.from_widths(1, (2, 1), seed=4, device=device))
        given, wanted = array("f", [0.5] * 12), array("f", [0.25] * 6)
        frames = tuple(memoryview(each).cast("B").cast("f", (6, 1, width)) for each, width in ((given, 2), (wanted, 1)))
        lists: tuple[list[Any], ...] = tuple(view.tolist() for view in frames)

        def change(*_: object) -> float:
            wanted[:] = array("f", [3.0] * 6)
            lists[1][:] = [[[3.0]]] * 6
            return 0.0

        def scores(_: object) -> object:
            change()
            return (0.0, 0.0) if many else 0.0

        held = lists if listed else frames
        lessons = [[[1.0, 0.0]]] * 4, [[[0.5]]] * 4
        settings: dict[str, Any] = {} if changing is None else {changing: scores if changing == "score" else change}
        history = networks.fit(*([each] * 2 if many else each for each in lessons), epochs=2, dt=0.1, tau_m=1.0, tau_r=1.0,
                               eta=0.01, validation=tuple([each] * 2 if many else each for each in held), **settings)
        return list(history.validation)

    def test_frames_written_between_passes_count(self) -> None:
        for device in available_devices():
            for many in (False, True):
                for listed in (False, True):
                    before = self.judged(device, many=many, listed=listed, changing=None)
                    for changing in ("callback", "score"):
                        with self.subTest(device=device, many=many, listed=listed, changing=changing):
                            after = self.judged(device, many=many, listed=listed, changing=changing)
                            self.assertEqual(after[0], before[0])
                            self.assertNotEqual(after[1], before[1])

    def test_another_number_of_frames_is_refused(self) -> None:
        held: tuple[list[Any], list[Any]] = [[[1.0, 0.0]]] * 4, [[[0.5]]] * 4

        def longer(epoch: int, loss: float) -> None:
            for each in held:
                each.append(each[0])

        with self.assertRaisesRegex(ValueError, "number of frames"):
            network(2, 1).fit(*map(list, held), epochs=3, dt=0.1, tau_m=1.0, tau_r=1.0, eta=0.01, validation=held,
                              callback=longer)


class OwnPopulationTest(unittest.TestCase):
    def test_a_population_is_judged_by_its_own_methods(self) -> None:
        calls: list[str] = []

        class Watched(GLEPopulation):
            def train(self, *lessons: Any, **settings: Any) -> tuple[float, ...]:
                calls.append("train")
                return super().train(*lessons, **settings)

            def reset_state(self) -> None:
                calls.append("reset")
                super().reset_state()

        frames, wanted, time = [[[[1.0, 0.5]]] * 3] * 2, [[[[0.5]]] * 3] * 2, dict(dt=0.1, tau_m=1.0, tau_r=1.0)
        for device in available_devices():
            with self.subTest(device=device):
                own, plain = (kind.from_widths(2, 1, (2, 1), seed=4, device=device) for kind in (Watched, GLEPopulation))
                calls.clear()
                for own_loss, loss in zip(own.evaluate(frames, wanted, from_rest=True, **time),
                                          plain.evaluate(frames, wanted, from_rest=True, **time)):
                    self.assertAlmostEqual(own_loss, loss, places=6)
                self.assertEqual(calls, ["reset", "train"])
                calls.clear()
                rates = [own.predict(frames, from_rest=True, **time), plain.predict(frames, from_rest=True, **time)]
                self.assertEqual(calls, ["reset"])
                self.assertEqual(*([list(rate.cast("B").cast("f")) for rate in each] for each in rates))


class WrittenNumbersTest(unittest.TestCase):
    def test_reports_refuse_to_be_written(self) -> None:
        curious = IntrinsicReward(novelty=1.0)
        curious.reward("a")
        objectives = Objectives(near=SquaredError())
        objectives.add(memoryview(array("f", (1.0,))).cast("B").cast("f", (1, 1, 1)), array("f", (0.0,)), targets=[0.0])
        for report in (curious.weights, curious.latest, curious.totals, objectives.losses, objectives.sizes):
            name, value = next(iter(report.items()))
            for write in (lambda r=report, n=name: r.__setitem__(n, 0.0), lambda r=report, n=name: r.pop(n),
                          lambda r=report: r.update(novelty=0.0), report.clear):
                with self.assertRaisesRegex(TypeError, "changes nothing"):
                    write()
            self.assertEqual(report[name], value)
            own = copy.copy(report)
            own[name] = 7.0
            self.assertIs(type(pickle.loads(pickle.dumps(report))), dict)
            self.assertEqual(json.loads(json.dumps(report)), dict(report))

    def test_lists_of_experts_are_assigned_whole(self) -> None:
        mixture = ExpertNetwork([network(2, 1), network(2, 1, seed=2)], network(2, 2, seed=3))
        mixture.rows([1.0, 2.0])
        with self.assertRaisesRegex(TypeError, "usage ="):
            mixture.usage[0] = 0
        mixture.usage = [0, 0]
        self.assertEqual(mixture.usage, [0, 0])
        teacher = SpecialisingExperts(mixture)
        for name in ("shares", "errors"):
            with self.assertRaisesRegex(TypeError, name):
                getattr(teacher, name)[0] = 1.0
            setattr(teacher, name, [0.25, 0.75])
            self.assertEqual(getattr(teacher, name), [0.25, 0.75])

    def test_arrays_refuse_to_be_written(self) -> None:
        noise, detector = NoiseEstimate(2), ChangeDetector(2)
        noise.observe([1.0, 2.0])
        protection = Protection(SignalTrainer(network(2, 1), dt=1.0, tau_m=1.0, tau_r=1.0))
        for shown in (noise.mean, noise.variance, noise.count, detector.usual, protection.importance):
            before = list(shown)
            for write in (lambda s=shown: s.__setitem__(0, 9.0), lambda s=shown: s.__setitem__(slice(1), s[:1]), shown.pop,
                          lambda s=shown: s.append(1.0), shown.reverse):
                with self.assertRaisesRegex(TypeError, "changes nothing"):
                    write()
            self.assertEqual(list(shown), before)
            for own in (shown[:], copy.copy(shown), copy.deepcopy(shown), pickle.loads(pickle.dumps(shown))):
                self.assertIs(type(own), array)
                own[0] = 9.0
                self.assertEqual(list(own)[1:], before[1:])
        self.assertEqual(list(noise.mean + noise.count), [1.0, 2.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()

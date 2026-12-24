"""What would share its numbers with a shallow copy, but not what it keeps about them, refuses one and says what to do instead."""

from __future__ import annotations

import os
import tempfile
import unittest
from array import array
from collections.abc import Callable
from copy import copy, deepcopy
from typing import Any

from elisa_learn import (GLEPopulation, LoopTrainer, MultilayerGLE, PolicyTrainer, RowTrainer, SignalTrainer, SuccessorAdapter,
                         SuccessorContextFilter, SuccessorPredictor)
from elisa_learn.estimation import CategoricalFilter, KalmanFilter, MixtureEstimator, ParticleFilter
from elisa_learn.experts import ExpertNetwork, SpecialisingExperts
from elisa_learn.hierarchy import PredictiveHierarchy
from elisa_learn.models import WorldModel
from elisa_learn.networks import DenseNetwork, RolloutLearner
from elisa_learn.plasticity import Controls

TIMING: dict[str, float] = {"dt": 0.1, "tau_m": 0.5, "tau_r": 0.2}
ROWS = array("f", (0.25 * place - 1.0 for place in range(12)))

SEEN = [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]]


def network(*widths: int, seed: int = 1, batch: int = 4) -> MultilayerGLE:
    return MultilayerGLE.from_widths(batch, widths or (3, 5, 2), seed=seed)


def categorical() -> CategoricalFilter:
    return CategoricalFilter([[0.9, 0.1], [0.2, 0.8]], [[0.7, 0.3], [0.1, 0.9]])


def kalman() -> KalmanFilter:
    return KalmanFilter([[1.0]], [[1.0]], mean=[0.0], covariance=[[1.0]], noise=[[0.1]], observation_noise=[[0.1]])


def particles() -> ParticleFilter:
    return ParticleFilter([[float(place)] for place in range(8)], lambda guess, action, dt, random: [guess[0] + random.gauss(0, 1)],
                          lambda seen, guess: -(seen - guess[0]) ** 2)


def mixture() -> MixtureEstimator:
    return MixtureEstimator([categorical(), CategoricalFilter([[0.5, 0.5], [0.5, 0.5]], [[0.6, 0.4], [0.4, 0.6]])])


def experts() -> ExpertNetwork:
    return ExpertNetwork([network(3, 2, seed=seed) for seed in range(2)], network(3, 2, seed=9))


def policy() -> PolicyTrainer:
    """One that has learned once and is in the middle of its next rollout."""
    trainer = PolicyTrainer(network(3, 6, 3, batch=2), **TIMING)
    for learns in (True, False):
        trainer.start(SEEN)
        trainer.step(array("f", (1.0, 0.0)), SEEN)
        if learns:
            trainer.learn(0.1)
    return trainer


def rollout() -> RolloutLearner:
    learner = RolloutLearner(DenseNetwork(2, (3, 6, 3), ("tanh", "linear")), **TIMING)
    learner.start(ROWS[:6])
    learner.step(array("f", (1.0, 0.0)), ROWS[6:])
    return learner


def recognition() -> SuccessorContextFilter:
    adapter = SuccessorAdapter(SuccessorPredictor(1, 2, (4,), 2, 1, **TIMING))
    return SuccessorContextFilter(adapter, {"known": adapter.state_dict()})


# Each with a word of the way to an independent one.
REFUSING: dict[str, tuple[Callable[[], Any], str]] = {
    "network": (network, r"its copy\(\)"),
    "population": (lambda: GLEPopulation.from_widths(2, 4, (3, 5, 2)), r"its copy\(\)"),
    "layer": (lambda: network().layers[0], "deepcopy"),
    "row trainer": (lambda: RowTrainer(network()), r"on\(network\.copy\(\)\)"),
    "signal trainer": (lambda: SignalTrainer(network(), **TIMING), r"on\(network\.copy\(\)\)"),
    "loop trainer": (lambda: LoopTrainer(network(), {1: 0}, **TIMING), r"on\(network\.copy\(\)\)"),
    "categorical filter": (categorical, "deepcopy"), "Kalman filter": (kalman, "deepcopy"),
    "particle filter": (particles, "deepcopy"), "mixture of estimators": (mixture, "deepcopy"),
    "hierarchy": (lambda: PredictiveHierarchy([2, 1]), "deepcopy"),
    "expert network": (experts, "copies of its networks"),
    "specialising experts": (lambda: SpecialisingExperts(experts()), "another ExpertNetwork"),
    "policy trainer": (policy, "deepcopy"), "rollout learner": (rollout, r"load\(\)s what its save\(\) wrote"),
    "context filter": (recognition, "the same contexts"),
    "controls": (lambda: Controls(RowTrainer(network()), learning_rate=0.1), r"its trial\(\)"),
}


def teach(trainer: RowTrainer) -> None:
    trainer.rows(ROWS)
    trainer.backward(array("f", [1.0] * 8))
    trainer.step(0.1)


def weights(model: MultilayerGLE) -> list[float]:
    return [value for layer in model.layers for value in layer.weights]


class ShallowCopies(unittest.TestCase):
    def test_they_are_refused_with_the_way_to_an_independent_one(self) -> None:
        for name, (make, instead) in REFUSING.items():
            with self.subTest(name), self.assertRaisesRegex(TypeError, instead):
                copy(make())

    def test_a_deep_copy_leaves_the_estimator_as_it_was(self) -> None:
        make: Callable[[], Any]
        for make, first, other in ((categorical, 1, 0), (kalman, [1.0], [9.0]), (particles, 1.0, 6.0), (mixture, 1, 0)):
            with self.subTest(make.__name__):
                alone, original = make(), make()
                for estimator in (alone, original):
                    estimator.predict()
                    estimator.correct(first)
                apart = deepcopy(original)
                for _ in range(20):
                    apart.predict()
                    apart.correct(other)
                for estimator in (alone, original):
                    estimator.predict()
                    estimator.correct(first)
                self.assertEqual(repr(original.belief()), repr(alone.belief()))
                self.assertNotEqual(repr(apart.belief()), repr(alone.belief()))

    def test_the_other_ways_give_learners_that_leave_this_one_alone(self) -> None:
        trainer = RowTrainer(network(), optimizer="adam")
        teach(trainer)
        controls = Controls(trainer, learning_rate=0.1)
        before, steps = weights(trainer.network), trainer.network.state_dict()["adam_steps"]
        for name, other in {"copy": trainer.on(trainer.network.copy()), "trial": controls.trial().trainer,
                            "deepcopy": RowTrainer(deepcopy(trainer.network), optimizer="adam")}.items():
            with self.subTest(name):
                assert isinstance(other, RowTrainer)
                teach(other)
                self.assertNotEqual(weights(other.network), before)
                self.assertEqual(weights(trainer.network), before)
                self.assertEqual(trainer.network.state_dict()["adam_steps"], steps)

    def test_an_expert_network_of_copies_learns_on_its_own(self) -> None:
        own = experts()
        other = ExpertNetwork([expert.network.copy() for expert in own.experts if isinstance(expert, RowTrainer)],
                              own.router.network.copy())
        before = weights(own.router.network)
        for expert in own.experts:
            assert isinstance(expert, RowTrainer)
            before += weights(expert.network)
        other.rows(ROWS)
        other.learn(0.5, array("f", [1.0] * 8))
        after = weights(own.router.network)
        for expert in own.experts:
            assert isinstance(expert, RowTrainer)
            after += weights(expert.network)
        self.assertEqual(after, before)

    def test_a_learner_from_rollouts_goes_on_twice(self) -> None:
        trainer = policy()
        before, steps = weights(trainer.network), trainer.steps
        other = deepcopy(trainer)
        other.step(array("f", (0.0, 1.0)), SEEN)
        other.learn(0.5)
        self.assertNotEqual(weights(other.network), before)
        self.assertEqual((weights(trainer.network), trainer.steps), (before, steps))

        learner = rollout()
        cells, steps = learner.network._cells[:], learner.steps
        with tempfile.TemporaryDirectory() as folder:
            of_network, of_rollout = os.path.join(folder, "network"), os.path.join(folder, "rollout")
            learner.network.save(of_network)
            learner.save(of_rollout)
            again = RolloutLearner(DenseNetwork.load(of_network), **TIMING)
            again.load(of_rollout)
        self.assertEqual(again.steps, steps)
        again.step(array("f", (0.0, 1.0)), ROWS[:6])
        again.learn(0.5)
        self.assertNotEqual(list(again.network._cells), list(cells))
        self.assertEqual((list(learner.network._cells), learner.steps), (list(cells), steps))

    def test_a_copy_that_loads_a_state_leaves_the_original_alone(self) -> None:
        """These two may be copied: a copy is the same learner until it loads a state of its own."""
        adapter = SuccessorAdapter(SuccessorPredictor(1, 2, (4,), 2, 1, **TIMING))
        unlearned = adapter.state_dict()
        adapter.update(adapter.capture(), 1, [1.0])
        learned = repr(adapter.state_dict())
        other = copy(adapter)
        self.assertEqual(repr(other.state_dict()), learned)
        other.load_state_dict(unlearned)
        other.update(other.capture(), 0, [5.0])
        self.assertEqual(repr(adapter.state_dict()), learned)
        self.assertNotEqual(repr(other.state_dict()), learned)

    def test_a_world_model_and_its_copy_are_one_learner(self) -> None:
        """They share everything that learns, so either goes on where the other stopped, as one model would."""
        seen, actions = [0.1 * step for step in range(5)], [step % 2 for step in range(4)]
        one, first = (WorldModel(1, actions=2, state=2, hidden=(4,), batch=1, seed=3) for _ in range(2))
        for model in (first, copy(first), first):
            for learner in (one, model):
                learner.learn(seen, actions, eta=0.1)
                learner.predict(1)
                learner.correct([0.5])
            self.assertEqual((weights(first.network), first.belief()), (weights(one.network), one.belief()))
            self.assertEqual(first.network.state_dict()["adam_steps"], one.network.state_dict()["adam_steps"])

    def test_deep_copies_leave_a_hierarchy_and_a_layer_alone(self) -> None:
        hierarchy = PredictiveHierarchy([2, 1])
        for _ in range(2):
            hierarchy.see(ROWS[:4])
            hierarchy.learn()
        before = repr(hierarchy.state_dict())
        apart = deepcopy(hierarchy)
        apart.see(ROWS[4:8])
        apart.learn(0.5)
        self.assertEqual(repr(hierarchy.state_dict()), before)
        layer = network().layers[0]
        first, own = layer.weights[0], deepcopy(layer)
        own.weights[0] = first + 1.0
        self.assertEqual(layer.weights[0], first)


if __name__ == "__main__":
    unittest.main()

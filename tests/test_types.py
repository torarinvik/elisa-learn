"""The settings that the package names for type checkers are those that its methods take."""

from __future__ import annotations

import inspect
import unittest
from typing import TYPE_CHECKING

import elisa_learn as package
from elisa_learn import DenseGLE, GLEPopulation, LoopTrainer, MultilayerGLE, RowTrainer, SignalTrainer, _types
from elisa_learn.networks import DenseNetwork, RolloutLearner

if TYPE_CHECKING:
    from collections.abc import Callable


def named(*methods: Callable[..., object], settled: tuple[str, ...] = ()) -> tuple[set[str], set[str]]:
    """The names that `methods` take by keyword alone, apart from `settled`: those a call must give, and those it may."""
    found = [parameter for method in methods for parameter in inspect.signature(method).parameters.values()
             if parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.name not in settled]
    needed = {parameter.name for parameter in found if parameter.default is inspect.Parameter.empty}
    return needed, {parameter.name for parameter in found} - needed


class SettingsTest(unittest.TestCase):
    def test_every_setting_is_named_and_needed_where_a_method_needs_it(self) -> None:
        network, population = MultilayerGLE, GLEPopulation
        held = tuple(inspect.signature(network.fit).parameters)
        timing = ("dt", "tau_m", "tau_r")
        for settings, expected in (
            (_types.ConstructorOptions, named(DenseGLE.__init__)),
            (_types.LayerOptions, named(DenseGLE.initialized, DenseGLE.__init__,
                                        settled=("activation", "initialization", "seed"))),
            (_types.NetworkOptions, named(network.from_widths, DenseGLE.initialized, DenseGLE.__init__,
                                          settled=("seed", "device"))),
            (_types.EvaluationSettings, named(network.evaluate)),
            (_types.EvaluationSettings, named(network.predict)),
            (_types.EvaluationSettings, named(population.evaluate)),
            (_types.EvaluationSettings, named(population.predict)),
            (_types.RunSettings, named(network.run, settled=("record_layer",))),
            (_types.TrainingSettings, named(network.train, settled=("record_layer",))),
            (_types.PopulationTraining, named(population.train)),
            (_types.NetworkStep, named(network.train, settled=("record_layer", *held))),
            (_types.PopulationStep, named(population.train, settled=held)),
            (_types.SequenceSettings, named(network.train_sequences)),
            (_types.SequenceSettings, named(network.train_examples)),
            (_types.SequenceSettings, named(population.train_sequences)),
            (_types.BlockSettings, named(network.train_blocks)),
            (_types.TrainerOptions, named(SignalTrainer.__init__)),
            (_types.RowOptions, named(SignalTrainer.__init__, settled=timing)),
            (_types.StepOptions, named(SignalTrainer.__init__, settled=(*timing, "optimizer", "credit", "trace_decay"))),
            (_types.LessonRule, named(RolloutLearner._rule)),
        ):
            with self.subTest(settings=settings.__name__):
                self.assertEqual((set(settings.__required_keys__), set(settings.__optional_keys__)), expected)

    def test_the_library_s_rule_is_what_a_network_makes_one_from(self) -> None:
        taken = [parameter for name, parameter in inspect.signature(DenseNetwork._rule).parameters.items() if name != "self"]
        rule = _types.LibraryRule
        self.assertEqual(set(rule.__required_keys__) | set(rule.__optional_keys__), {each.name for each in taken})
        self.assertEqual(set(rule.__required_keys__), {each.name for each in taken if each.default is each.empty})

    def test_learners_that_pass_settings_on_name_no_others_of_their_own(self) -> None:
        for trainer in (LoopTrainer, RowTrainer):
            own = set(inspect.signature(trainer.__init__).parameters) - {"self", "network", "options"}
            self.assertFalse(own & set(_types.TrainerOptions.__annotations__), trainer.__name__)

    def test_the_package_has_the_names_it_exports(self) -> None:
        for name in package.__all__:
            self.assertTrue(hasattr(package, name), name)


if __name__ == "__main__":
    unittest.main()

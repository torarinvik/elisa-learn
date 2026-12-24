"""Successor predictors in the library's files, which Elisa and C programs save and load too."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint32, c_uint64
from typing import TYPE_CHECKING, Any

from .._handles import Handle, done
from .._library_calls import fields, lend, quick, sizing
from .._owned import ADAM_STEPS, MOMENTS, STEPS, at_home
from ._learning_rules import LearningRule, LearningRules

if TYPE_CHECKING:
    from .._types import FilePath, Optimizer
    from ._successor import SuccessorPredictor

_KIND = "successor_predictor"
# The library's status for a setting that the C interface has no place for.
_SETTING = 11
# Where a network's counts say how many layers it has, and where its widths begin.
_LAYERS, _WIDTHS = 1, 5


class _Design(Structure):
    """`ElisaLearnSuccessorDesign`."""

    _fields_ = fields(c_uint64, "batch", "inputs", "actions", "features", "seed")


class _Rule(Structure):
    """`ElisaLearnSuccessorRule`."""

    _fields_ = [*fields(c_double, "dt", "tau_m", "tau_r", "eta", "momentum", "second_decay", "epsilon"),
                *fields(c_uint32, "adam", "threads")]


def save(predictor: SuccessorPredictor, path: FilePath, optimizer: Optimizer | None) -> None:
    """Keep a predictor in a file, with the optimizer that it goes on learning by."""
    network = predictor._network if predictor._network.device == "cpu" else predictor._network.copy(device="cpu")
    learning = predictor._rules.to_keep(network._adam_steps, optimizer)
    home, timing = at_home(network, learning.moments), predictor._timing
    home.scaled()
    design = _Design(actions=predictor._actions, features=predictor._feature_width)
    rule = _Rule(**timing, adam=learning.optimizer == "adam", momentum=learning.momentum, second_decay=learning.second_decay,
                 epsilon=learning.epsilon)
    described = array("f", (value for row in predictor.action_descriptors or () for value in row))
    Handle(_KIND, byref(design), byref(rule), *lend(described), *lend(home.counts), *lend(home._cells), how="over").save(path)


def loaded(path: FilePath) -> tuple[Handle, dict[str, Any], LearningRule]:
    """The model in a file, what a predictor like it is made with, and how it learns."""
    model = Handle.load(_KIND, path)
    described = array("f", bytes(4 * sizing(f"{_KIND}_described")(model.number)))
    design, rule = _Design(), _Rule()
    status = quick(f"{_KIND}_describe")(model.number, byref(design), byref(rule), *lend(described))
    if status == _SETTING:
        raise ValueError("the file's predictor learns by Nesterov's momentum, which only Elisa programs have for predictors")
    done(status)
    learning = LearningRule.of_file("adam" if rule.adam else "sgd", rule.momentum, rule.second_decay, rule.epsilon)
    width = len(described) // design.actions
    rows = [described[first:first + width] for first in range(0, len(described), width)] if width else None
    counts, _ = model.lent("Qf")
    return model, {"batch": design.batch, "observation_width": design.inputs, "hidden_widths": counts[_WIDTHS + 1:_WIDTHS + counts[_LAYERS]],
                   "actions": design.actions, "feature_width": design.features, "dt": rule.dt, "tau_m": rule.tau_m, "tau_r": rule.tau_r,
                   "action_descriptors": rows}, learning


def take_over(predictor: SuccessorPredictor, model: Handle, learning: LearningRule) -> None:
    """Give a predictor made like a model what the model has learned and how, and where its histories are."""
    counts, cells = model.lent("Qf")
    home = at_home(predictor._network, counts[MOMENTS])
    if home.counts[:STEPS] != counts[:STEPS] or home.counts[MOMENTS:] != counts[MOMENTS:] or len(home._cells) != len(cells):
        raise ValueError("the file's network is not one that a SuccessorPredictor makes")
    home._cells[:] = cells
    home.counts[STEPS], home.counts[ADAM_STEPS] = counts[STEPS], counts[ADAM_STEPS]
    home.show_scales()
    predictor._rules = LearningRules.of_file(learning, counts[ADAM_STEPS])

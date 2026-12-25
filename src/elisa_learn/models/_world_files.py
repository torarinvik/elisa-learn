"""Models of a world in the library's files, which Elisa and C programs save and load too."""

from __future__ import annotations

from array import array
from ctypes import byref, c_char_p, c_uint32
from os import fsencode
from typing import TYPE_CHECKING, Any

from .._handles import done
from .._library_calls import lend, quick
from .._library_files import rows_and_hidden
from .._owned import at_home

if TYPE_CHECKING:
    from ctypes import Structure

    from .._handles import Handle
    from .._types import FilePath
    from ._world_model import WorldModel

# Where the memory says what a model was made with, as `WorldCell` in the library.
_FEATURES, _STATE, _ACTIONS, _PARTS, _TIMED, _FLOOR, _WITHHOLD, _SEED = range(8)


def save(model: WorldModel, path: FilePath) -> None:
    """Keep a model with its network and its rule."""
    lent = model._resident.lent()
    at_home(model.network).scaled()
    done(quick("world_save_whole")(*lent, *model._stands, model._runs, c_uint32(not model.actions.discrete), c_char_p(fsencode(path))))


def settings_of(world: Handle, rule: Structure) -> dict[str, Any]:
    """What a model like one of the library's is made with. `rule` has room for how it learns."""
    vectors = array("I", (0,))
    world.does("rule", byref(rule), *lend(vectors))
    counts, _, memory = world.lent("Qfd")
    batch, hidden = rows_and_hidden(counts)
    learning = (dict(optimizer="adam", betas=(rule.momentum, rule.second_decay), epsilon=rule.epsilon) if rule.adam else
                dict(optimizer="sgd", momentum=rule.momentum, nesterov=rule.nesterov != 0))
    return dict(observation_width=int(memory[_FEATURES]), state=int(memory[_STATE]), hidden=hidden, batch=batch,
                futures=int(memory[_PARTS]) or 1, timed=memory[_TIMED] != 0, floor=memory[_FLOOR],
                withhold=memory[_WITHHOLD], seed=int(memory[_SEED]), dt=rule.dt, tau_m=rule.tau_m, tau_r=rule.tau_r,
                weight_decay=rule.weight_decay, **{"action_width" if vectors[0] else "actions": int(memory[_ACTIONS])},
                **learning)

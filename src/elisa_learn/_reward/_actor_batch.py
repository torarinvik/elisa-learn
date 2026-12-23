"""Actor and critic heads that step many environments in one native call."""

from __future__ import annotations

import os
from array import array
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from functools import lru_cache, partial
from operator import index
from typing import TYPE_CHECKING, Any, Final

from .. import _library_binding
from .._arguments import _step_parameters, _thread_count
from .._layers import _sequence_buffer
from .._library_calls import choice, in_pieces, lend, quick
from .._network import MultilayerGLE
from ..networks._dense_network import PARTS, DenseNetwork
from ..networks._native_fit import _extras
from ._critics import Critic, CriticSet, learning_rate, unit_interval
from ._environment import turns_taken

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from typing import SupportsIndex

    from .. import Buffer, _Matrix
    from ._environment import NativeEnvironment

_SEEDS: Final = 2**32
_COUNTS: Final = (POINTER(c_uint64), c_size_t)
_CELLS: Final = (POINTER(c_float), c_size_t)
_REALS: Final = (POINTER(c_double), c_size_t)
_CHOICES: Final = (POINTER(c_uint32), c_size_t)
_POLICY: Final = (*_COUNTS, *_CELLS, *_REALS)
# How each letter of a buffer reads in C.
_KINDS: Final = {"d": c_double, "f": c_float, "I": c_uint32, "Q": c_uint64}
# Where the library keeps the network's counts, its steps among them, and the parts of the values that Python shows.
_NETWORK, _STEPS = 7, 9
_CRITIC_WEIGHTS, _ACTOR, _CRITIC, _PROBABILITIES, _ERRORS, _CRITIC_ERRORS = 4, 5, 6, 11, 12, 13
_CANCELLED: Final = 5
_NONE: Final = lend(array("d"))
# The parts of a layer that hold numbers and stay at one address.
_SHOWN: Final = tuple(name for name in PARTS if name != "eta_scale")


class Rule(Structure):
    """`ElisaLearnPolicyRule`."""

    _fields_ = [(name, c_double) for name in ("dt", "tau_m", "tau_r", "actor_rate", "actor_decay", "hidden_rate",
                                              "hidden_decay", "hidden_limit")]


# The parameters of each function that answers a status, as elisa_learn_policies.h declares them.
SIGNATURES: Final = {
    "describe": (*_COUNTS, *_COUNTS, c_uint64, c_uint64, c_uint64, c_uint64, c_uint32),
    "sizes": (*_COUNTS, *_COUNTS, *_COUNTS),
    "place": (*_COUNTS, c_uint64, *_COUNTS),
    "begin": (*_POLICY, *_COUNTS, *_CELLS, POINTER(Rule), *_REALS, c_uint32),
    "act": (*_POLICY, *_CELLS, c_uint32, *_CHOICES),
    "learn": (*_POLICY, *_REALS, *_REALS, *_CHOICES, *_CELLS, c_uint32, *_CHOICES),
    "practise": (*_POLICY, c_void_p, c_uint32, *_CHOICES, *_REALS, *_COUNTS, POINTER(c_uint32)),
    "save": (*_POLICY, c_char_p),
    "saved": (c_char_p, *_COUNTS),
    "load": (*_POLICY, c_char_p),
}


@lru_cache(maxsize=1)
def _functions() -> dict[str, Any]:
    return _library_binding.functions("policy_", SIGNATURES, c_int32)


def _call(name: str, *arguments: object) -> None:
    status = _functions()[name](*arguments)
    if status:
        raise ValueError(_library_binding.explained(status))


def _borrowed(values: Any) -> tuple[Any, int]:
    """A flat buffer and its length for one call, copied only where it is read-only."""
    view = memoryview(values)
    if not len(view):
        return None, 0
    kind = _KINDS[view.format] * len(view)
    return (kind.from_buffer_copy(view) if view.readonly else kind.from_buffer(view)), len(view)


def _lent(values: Any, code: str) -> Any:
    """A flat buffer of native `code` values as it is, or None where the values need converting."""
    if type(values) is array and values.typecode == code:
        return values
    try:
        view = memoryview(values)
    except TypeError:
        return None
    return view if view.format == code and view.ndim == 1 and view.c_contiguous and len(view) else None


def _described(model: MultilayerGLE) -> DenseNetwork:
    """The network in the library's layout, with everything it has learned."""
    layers = model._layers
    moments = 2 if any(len(layer.second_moment) for layer in layers) else int(any(len(layer.velocity) for layer in layers))
    native = DenseNetwork._described(1, layers[0].batch, [layers[0].inputs, *(layer.outputs for layer in layers)],
                                     [layer.activation for layer in layers], [_extras(layer) for layer in layers], moments)
    for position, layer in enumerate(layers):
        native.part(position, "eta_scale")[0] = layer.eta_scale
        for name in _SHOWN:
            values = getattr(layer, name)
            if values is not None and len(values):
                native.part(position, name)[:] = memoryview(values)
    native._counts[2], native._counts[3] = model._steps, model._adam_steps
    return native


class BatchActorCritic:
    """Learn discrete actions in many environments at once from a CPU MultilayerGLE.

    The network is copied to one row per environment. All rows share two
    linear heads with biases, which start at zero, and each row keeps its
    own activity and eligibility traces. Elisa advances every row, applies
    the TD(lambda) updates in row order, and draws the next actions in one
    call, so the cost in Python does not grow with the number of rows.
    threads caps how many threads wide layers spread over.

    The network stays as it is unless hidden_learning_rate is positive, which
    also teaches the hidden layers the policy reads, as it does in
    ActorCritic. hidden_update_limit then caps how far one environment's
    reward moves them, and critics adds critics by name.

    The state is three arrays this object owns, and everything else happens
    in the library. save() writes the state, pending actions included, and
    load() carries on from it. A copy or a pickled agent carries on too.
    """

    def __init__(self, model: MultilayerGLE, actions: SupportsIndex, environments: SupportsIndex, *, dt: float,
                 tau_m: float, tau_r: float, actor_learning_rate: float, critic_learning_rate: float,
                 gamma: float = 0.99, lambda_actor: float = 0.0, lambda_critic: float = 0.0,
                 record_layer: SupportsIndex = -2, seed: int = 0, threads: SupportsIndex | None = None,
                 hidden_learning_rate: float = 0.0, lambda_hidden: float = 0.0, hidden_update_limit: float = 0.0,
                 critics: Mapping[str, Critic] | None = None) -> None:
        actions, rows, record_layer, seed = map(index, (actions, environments, record_layer, seed))
        if min(actions, rows) < 1:
            raise ValueError("actions and environments must be positive")
        if type(model) is not MultilayerGLE or model.device != "cpu":
            raise ValueError("BatchActorCritic expects a CPU MultilayerGLE")
        layer_count = len(model._layers)
        if not -layer_count <= record_layer < layer_count - 1 or record_layer == -1:
            raise ValueError("record_layer must select a hidden layer")
        if not 0 <= seed < _SEEDS:
            raise ValueError("seed must be a nonnegative 32-bit integer")
        _step_parameters(1, dt, tau_m, tau_r, 0.0)
        gamma = unit_interval(gamma, "gamma")
        own = Critic(gamma, 1.0, "reward", learning_rate(critic_learning_rate, "critic_learning_rate"),
                     unit_interval(lambda_critic, "lambda_critic"))
        self._critics = CriticSet(own, critics)
        self._threads = _thread_count(threads)
        rule = Rule(dt, tau_m, tau_r, learning_rate(actor_learning_rate, "actor_learning_rate"),
                    unit_interval(lambda_actor, "lambda_actor"),
                    learning_rate(hidden_learning_rate, "hidden_learning_rate"),
                    unit_interval(lambda_hidden, "lambda_hidden"),
                    learning_rate(hidden_update_limit, "hidden_update_limit"))
        layer = record_layer % layer_count
        taught = rule.hidden_rate > 0.0
        if taught and any(own.tau_m is not None or own.tau_r is not None or own.activation == "softmax"
                          for own in model._layers[:layer + 1]):
            raise ValueError("hidden_learning_rate requires hidden layers without time constants of their own")
        copied = model.with_batch(rows)
        copied._models(dt)
        native = _described(copied)
        counts, cells, values = array("Q", bytes(8 * (_NETWORK + len(native._counts) + rows))), c_uint64(), c_uint64()
        _call("describe", *_borrowed(counts), *_borrowed(native._counts), rows, actions, len(self._critics), layer, taught)
        _call("sizes", *_borrowed(counts), byref(cells), 1, byref(values), 1)
        self._hold(copied, counts, array("f", bytes(4 * cells.value)), array("d", bytes(8 * values.value)))
        _call("begin", *self._policy, *_borrowed(native._counts), *_borrowed(native._cells), byref(rule),
              *_borrowed(self._critics.settings), seed)

    def _hold(self, model: MultilayerGLE, counts: array[int], cells: array[float], values: array[float]) -> None:
        """Own these arrays, and show `model`'s layers and the live views from them."""
        self._counts, self._cells, self._values = counts, cells, values
        self._policy = (*_borrowed(counts), *_borrowed(cells), *_borrowed(values))
        self._steps = {name: partial(quick(f"policy_{name}"), *lend(counts), *lend(cells), *lend(values))
                       for name in ("act", "learn")}
        self._rows, self._inputs = counts[_NETWORK], model._layers[0].inputs
        self._pending = array("I", counts[-self._rows:])
        self._answer = choice(self._threads), *lend(self._pending)
        self._own = {id(owned) for owned in (counts, cells, values, self._pending)}
        self._chosen = memoryview(self._pending).toreadonly()
        self._errors = self._part(_ERRORS).toreadonly()
        self._seen: Any = None
        self._frames: tuple[Any, int] = None, 0
        # Only where the parts of a network of this shape lie is asked of this one.
        shape = DenseNetwork._described(1, self._rows, [self._inputs, *(layer.outputs for layer in model._layers)],
                                        [layer.activation for layer in model._layers],
                                        [_extras(layer) for layer in model._layers], counts[_NETWORK + 4])
        whole = memoryview(cells)
        for position, layer in enumerate(model._layers):
            views = {}
            for name in _SHOWN:
                shown = getattr(layer, name)
                if shown is not None and len(shown):
                    first, length = shape._place(position, name)
                    views[name] = whole[first:first + length]
            layer._install_packed_views(views)
        self._model = model

    def _part(self, number: int) -> memoryview:
        """The live values of one of the policy's parts, as the library numbers them."""
        found = (c_uint64 * 2)()
        _call("place", *_borrowed(self._counts), number, found, 2)
        return memoryview(self._values)[found[0]:found[0] + found[1]]

    def __getstate__(self) -> dict[str, Any]:
        return {"counts": self._counts[:], "cells": self._cells[:], "values": self._values[:],
                "network": self._model.state_dict(), "critics": self._critics, "threads": self._threads}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._critics, self._threads = state["critics"], state["threads"]
        self._hold(MultilayerGLE.from_state_dict(state["network"]), state["counts"][:], state["cells"][:],
                   state["values"][:])

    def save(self, path: str | os.PathLike[str]) -> None:
        """Replace the file at `path` in one step with a checkpoint, which any language can load."""
        _call("save", *self._policy, os.fsencode(path))

    def load(self, path: str | os.PathLike[str]) -> None:
        """Carry on from the checkpoint at `path`, whose agent must have this one's shape. Its settings come with it."""
        name, lengths = os.fsencode(path), (c_uint64 * 3)()
        _call("saved", name, lengths, 3)
        counts, cells, values = (array(code, bytes(size * length)) for code, size, length
                                 in zip("Qfd", (8, 4, 8), lengths))
        _call("load", *_borrowed(counts), *_borrowed(cells), *_borrowed(values), name)
        # Seeds, draws and steps differ between agents of one shape, and so do the pending actions.
        alike = counts[:]
        for moving in (slice(4, 7), slice(_STEPS, _STEPS + 2), slice(len(counts) - self._rows, len(counts))):
            alike[moving] = self._counts[moving]
        if alike != self._counts:
            raise ValueError("the checkpoint holds an agent of another shape")
        pending = array("I", counts[-self._rows:])
        for kept, loaded in ((self._counts, counts), (self._cells, cells), (self._values, values), (self._pending, pending)):
            memoryview(kept)[:] = memoryview(loaded)
        self._model._steps, self._model._adam_steps = counts[_STEPS], counts[_STEPS + 1]

    @property
    def actor_weights(self) -> tuple[tuple[float, ...], ...]:
        """One row of actor weights per action, each ending in its bias."""
        actor = self._part(_ACTOR)
        width = len(actor) // self._counts[0]
        return tuple(tuple(actor[start:start + width]) for start in range(0, len(actor), width))

    @property
    def critic_weights(self) -> tuple[float, ...]:
        """The critic's weights, with the bias in the final position."""
        weights = self._part(_CRITIC)
        return tuple(weights[:len(weights) // len(self._critics)])

    @property
    def network(self) -> MultilayerGLE:
        """The network every environment shares, with one row per environment."""
        return self._model

    @property
    def critic_errors(self) -> memoryview:
        """Each environment's TD errors at the last rewards, a live read-only view of one column per critic."""
        return self._part(_CRITIC_ERRORS).cast("B").cast("d", (self._rows, len(self._critics))).toreadonly()

    @property
    def critic_mix(self) -> dict[str, float]:
        """How much each critic's error counts in what teaches the policy, by name."""
        return dict(zip(self._critics.names, self._part(_CRITIC_WEIGHTS)))

    def set_critic_mix(self, weights: Mapping[str, float]) -> None:
        """Change how much the named critics' errors count in what teaches the policy."""
        self._critics.set_weights(self._part(_CRITIC_WEIGHTS), weights)

    @property
    def actions(self) -> memoryview:
        """Each environment's pending action, as a live read-only view of unsigned integers."""
        return self._chosen

    @property
    def probabilities(self) -> memoryview:
        """The policy each pending action was drawn from, as a live read-only (environments, actions) view."""
        return self._part(_PROBABILITIES).cast("B").cast("d", (self._rows, self._counts[0])).toreadonly()

    def start(self, observations: Iterable[_Matrix] | Buffer) -> memoryview:
        """Begin a new episode in every environment and return each one's first action.

        Observations have shape (steps, environments, width). Pass one packed
        FP32 buffer to avoid copying.
        """
        self._run("act", observations)
        return self._chosen

    def step(self, rewards: Iterable[float], observations: Iterable[_Matrix] | Buffer,
             terminated: Iterable[bool] | None = None, *, streams: Mapping[str, Iterable[float]] | None = None,
             elapsed: Iterable[float] | None = None) -> memoryview:
        """Credit every pending action, choose the next ones, and return the TD errors.

        Give one reward per environment. A flat buffer of doubles, such as
        an array or a NumPy array, is read without copying, as is a buffer
        of unsigned integers for `terminated`. Where `terminated` is true the episode ended: the update
        does not bootstrap, the row starts from rest, and its observation
        is the first of a new episode. Elsewhere the observation follows
        the action. The returned errors are a live read-only view.

        streams gives the other critics' rewards by stream name, one per
        environment, and elapsed how much time each transition took, counted
        in the steps gamma discounts.
        """
        if not self._counts[6]:
            raise RuntimeError("start() the environments before stepping them")
        if len(self._critics) == 1 and not streams:
            gained = _lent(rewards, "d") or array("d", rewards)
        else:
            gained = self._critics.packed_rewards(rewards, streams, self._rows)
        spans = _NONE if elapsed is None else lend(_lent(elapsed, "d") or array("d", elapsed))
        ended = _NONE if terminated is None else lend(_lent(terminated, "I") or array("I", map(bool, terminated)))
        self._run("learn", observations, *lend(gained), *spans, *ended)
        return self._errors

    def practise(self, environment: NativeEnvironment, turns: SupportsIndex) -> memoryview:
        """Take many turns in the library, and return the rewards, an array of shape (turns, environments).

        It is what start() and as many calls of step() do, while environment
        answers the actions in place of the caller, and there are fewer
        turns where that ended them. An agent whose actions wait for their
        rewards carries on; any other first asks what there is to see. With
        several critics these are the first one's rewards.
        """
        turns = index(turns)
        if turns < 1:
            raise ValueError("turns must be positive")
        gained, taken = array("d", bytes(8 * turns * self._rows)), array("Q", (0,))
        rewards = memoryview(gained)

        def piece(done: int, asked: int) -> int:
            part = rewards[done * self._rows:(done + asked) * self._rows]
            status = _functions()["practise"](*self._policy, environment.address, self._threads,
                                              *_borrowed(self._pending), *_borrowed(part), *_borrowed(taken), None)
            self._ran()
            environment.raise_failure()
            if status not in (0, _CANCELLED):
                raise ValueError("the environments must match the agent and give finite rewards, and the action "
                                 f"probabilities must be finite: {_library_binding.explained(status)}")
            return taken[0]

        return turns_taken(gained, in_pieces(turns, piece), self._rows)

    def _run(self, name: str, observations: Iterable[_Matrix] | Buffer, *outcome: object) -> None:
        if observations is self._seen:
            frames = self._frames
        else:
            values = _sequence_buffer(observations, self._rows, self._inputs, "observations", borrow=True)
            if type(values) is memoryview and id(values.obj) in self._own:
                raise ValueError("observations must not share the agent's own state")
            frames = lend(values)
            # A view of immutable bytes holds the same frames whenever the same object returns.
            if type(values) is memoryview and type(values.obj) is bytes:
                self._seen, self._frames = observations, frames
        status = self._steps[name](*outcome, *frames, *self._answer)
        if status:
            raise ValueError("observations, rewards and terminated must match the environments, with finite rewards "
                             f"and action probabilities: {_library_binding.explained(status)}")
        self._ran()

    def _ran(self) -> None:
        """Note how far the library has taken the network."""
        self._model._steps = self._counts[_STEPS]
        self._model._block_learner.continues = False

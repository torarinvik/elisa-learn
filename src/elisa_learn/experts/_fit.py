"""Expert networks that learn from many examples in one call to the library."""

from __future__ import annotations

from array import array
from operator import add, index
from typing import TYPE_CHECKING, Final

from .._arguments import _finite_fp32
from .._credit import RowTrainer
from .._credit._buffers import flat
from .._descent import _wanted_moments
from .._layers import _cpu_backend
from ..networks import DenseNetwork, MixtureLearner
from ..networks._mixture_learner import Step
from ..networks._native_fit import _extras

if TYPE_CHECKING:
    from collections.abc import Buffer, Iterator

    from .._network import MultilayerGLE
    from ..objectives._objective import Objective
    from ._network import ExpertNetwork

# What a lesson changes in a layer, and the parts that only some optimizers need.
_LEARNED: Final = ("weights", "bias", "velocity", "second_moment")
_MOMENTS: Final = _LEARNED[2:]
# Where a mixture's state counts its answers, keeps what it knows of rewards, and begins with what it says of every expert:
# the rows it answered, its cost, whether it is awake, and its steps.
_ANSWERS, _MEMORY, _FIXED = 4, slice(5, 7), 9
_ANSWERED, _AWAKE, _STEPS = 0, 2, 3


def _lent(network: MultilayerGLE, batch: int, wanted: tuple[str, ...]) -> DenseNetwork:
    """A copy of what the network learned, in the library's layout, that answers `batch` rows."""
    layers = network._layers
    if any(_extras(layer) for layer in layers):
        raise ValueError("fit() takes networks whose layers have only weights and biases")
    kept = max(position + 1 if name in wanted or any(len(getattr(layer, name)) for layer in layers) else 0
               for position, name in enumerate(_MOMENTS))
    native = DenseNetwork._described(1, batch, [layers[0].inputs, *(layer.outputs for layer in layers)],
                                     [layer.activation for layer in layers], [()] * len(layers), kept)
    for position, layer in enumerate(layers):
        native.part(position, "eta_scale")[0] = layer.eta_scale
        for name in _LEARNED:
            if len(values := getattr(layer, name)):
                native.part(position, name)[:] = memoryview(values)
    native._counts[2:4] = array("Q", (network._steps, network._adam_steps))
    return native


class _Loan:
    """A copy of an expert network in the library's layout, and the way back."""

    def __init__(self, owner: ExpertNetwork, batch: int, wanted: tuple[str, ...]) -> None:
        self._owner, self._wanted = owner, wanted
        self._networks = [owner.router.network, *(expert.network for expert in owner.experts)]
        self._natives = [_lent(network, batch, wanted) for network in self._networks]
        router, *experts = self._natives
        # Without Adam, a router's velocity counts the mean gradient once for each row of the batch.
        self._pace = 1.0 if "second_moment" in wanted else batch / self._networks[0].layers[0].batch
        for velocity in self._velocities():
            _cpu_backend().scale_values(velocity, self._pace)
        self.mixture = MixtureLearner(router, experts, keep=owner._choice["kept"], price=1.0, costs=owner._costs,
                                      entropy=owner._entropy, seed=owner._seed & 0xffffffff, threads=owner.router._threads)
        self.mixture._state[_ANSWERS], self.mixture._state[_MEMORY] = owner._step, owner._memory
        self._every(_AWAKE)[:] = array("d", owner._awake)
        self._every(_STEPS)[:] = array("d", (network._adam_steps for network in self._networks[1:]))

    def _every(self, part: int) -> memoryview:
        """What the state says of every expert."""
        count = len(self._owner.experts)
        return memoryview(self.mixture._state)[_FIXED + part * count:_FIXED + (part + 1) * count]

    def _velocities(self) -> Iterator[memoryview]:
        """The velocities of the router's copy, where it has to have them in its own measure."""
        if self._pace != 1.0:
            for position in range(len(self._networks[0].layers)):
                if len(velocity := self._natives[0].part(position, "velocity")):
                    yield velocity

    def give_back(self) -> None:
        owner, state, answered = self._owner, self.mixture._state, array("Q", map(int, self._every(_ANSWERED)))
        router, answers = self._networks[0], int(state[_ANSWERS]) - owner._step
        # The router learns how to mix several answers, and from rewards.
        guided = answers > 0 and (owner._choice["kept"] > 1 or state[_MEMORY] != owner._memory)
        steps = self._natives[0]._counts[3], *map(int, self._every(_STEPS))
        for velocity in self._velocities():
            _cpu_backend().scale_values(velocity, 1.0 / self._pace)
        for network, native, taken, learned in zip(self._networks, self._natives, steps, (guided, *answered)):
            if learned:
                self._take(network, native)
            network._adam_steps = taken
        router._steps += answers
        owner._step, owner._memory[:] = int(state[_ANSWERS]), state[_MEMORY]
        owner._usage_bound += sum(answered)
        if owner._route_usage is not None and owner._usage_bound < 1 << 64:
            owner._route_usage[:] = array("Q", map(add, owner._route_usage, answered))
        else:
            owner.usage[:] = map(add, owner.usage, answered)

    def _take(self, network: MultilayerGLE, native: DenseNetwork) -> None:
        """Take over what a copy learned, and the moments that its optimizer needs."""
        if self._wanted:
            network._start_moments(self._wanted)
        for position, layer in enumerate(network._layers):
            for name in _LEARNED:
                if len(values := getattr(layer, name)):
                    memoryview(values)[:] = native.part(position, name)
        network._block_learner.continues = False


def fit(self: ExpertNetwork, inputs: Buffer, targets: Buffer, objective: Objective, *, eta: float, epochs: int = 1,
        batch: int = 32, explore: bool = False, shuffled: bool = True, seed: int = 0, patience: int | None = None,
        min_delta: float = 0.0) -> array[float]:
    """Learn from many examples in one call, and return each epoch's mean loss.

    It is what rows() and learn() do with `batch` of the rows in `inputs` at a
    time. The last batch of an epoch is filled up from the epoch's first
    examples. objective is one of elisa_learn.objectives that compares outputs
    with what they should have been, which `targets` gives for every row. With
    explore=True the router draws the experts, and learns whom to choose from
    minus each row's loss. Every epoch takes the examples in a new order unless
    shuffled is false. Stop after `patience` epochs without improving the best
    loss by more than `min_delta`. Ctrl-C ends it between two batches. The
    experts must be networks themselves, and not mixtures.
    """
    if not all(type(expert) is RowTrainer for expert in self.experts):
        raise ValueError("fit() takes experts that are networks, and not mixtures")
    if any(trainer._credit != "reverse" for trainer in (self.router, *self.experts)):
        raise ValueError("fit() reverses its blocks, so it takes credit='reverse'")
    self._check_layout_change()
    eta, batch = _finite_fp32(eta, "eta"), index(batch)
    inputs, targets = flat(inputs, "inputs"), flat(targets, "targets")
    if batch < 1 or not len(inputs) or len(inputs) % self._inputs:
        raise ValueError("batch must be at least 1, and inputs whole rows")
    momentum, nesterov, adam = self.router._rule
    loan = _Loan(self, min(batch, len(inputs) // self._inputs), _wanted_moments(momentum, adam))
    step = Step(eta, self.router._weight_decay, momentum, adam["second_decay"], adam["epsilon"], nesterov, adam["stepping"],
                self.router._threads)
    self._forward_valid = False
    try:
        return loan.mixture._practise(inputs, targets, objective, step, epochs=epochs, explore=explore, shuffled=shuffled,
                                      seed=seed, patience=patience, min_delta=min_delta)
    finally:
        loan.give_back()

"""Expert networks that learn from many examples in one call to the library."""

from __future__ import annotations

from array import array
from operator import add, index
from typing import TYPE_CHECKING, Final, SupportsIndex

from .._arguments import _finite_fp32
from .._credit import RowTrainer
from .._credit._buffers import flat
from .._descent import _wanted_moments
from .._layers import DenseGLE, _cpu_backend
from ..networks import DenseNetwork, MixtureLearner
from ..networks._mixture_learner import Step
from ..networks._native_fit import _extras

if TYPE_CHECKING:
    from typing_extensions import Self

    from .._network import MultilayerGLE
    from .._types import Floats, Numbers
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
    if any(type(layer) is not DenseGLE or _extras(layer) for layer in layers):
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


class Loan:
    """A copy of an expert network in the library's layout, which learns until the block ends and is then given back.

    `competing` is how many experts compete for each row, where they do, instead of how many answer it.
    """

    def __init__(self, owner: ExpertNetwork, batch: int, eta: float, competing: int = 0) -> None:
        trainers = [expert for expert in owner.experts if type(expert) is RowTrainer]
        if len(trainers) != len(owner.experts):
            raise ValueError("fit() takes experts that are networks, and not mixtures")
        if any(trainer._credit != "reverse" for trainer in (owner.router, *trainers)):
            raise ValueError("fit() reverses its blocks, so it takes credit='reverse'")
        owner._check_layout_change()
        momentum, nesterov, adam = owner.router._rule
        self._owner, self._wanted, self._competing = owner, _wanted_moments(momentum, adam), competing > 0
        self.step = Step(_finite_fp32(eta, "eta"), owner.router._weight_decay, momentum, adam["second_decay"], adam["epsilon"],
                         nesterov, adam["stepping"], owner.router._threads)
        self._networks = [owner.router.network, *(expert.network for expert in trainers)]
        if len(set(map(id, self._networks))) != len(self._networks):
            raise ValueError("fit() takes experts and a router that are networks of their own")
        self._natives = [_lent(network, batch, self._wanted) for network in self._networks]
        router, *experts = self._natives
        # Without Adam, a router's velocity counts the mean gradient once for each row of the batch.
        self._pace = 1.0 if adam["stepping"] else batch / self._networks[0].layers[0].batch
        self._scale_velocities(self._pace)
        self.mixture = MixtureLearner(router, experts, keep=competing or owner._choice["kept"], price=1.0, costs=owner._costs,
                                      entropy=owner._entropy, seed=owner._seed & 0xffffffff, threads=owner.router._threads)
        self.mixture._state[_ANSWERS], self.mixture._state[_MEMORY] = owner._step, owner._memory
        self._every(_AWAKE)[:] = array("d", owner._awake)
        self._every(_STEPS)[:] = array("d", (network._adam_steps for network in self._networks[1:]))

    def _every(self, part: int) -> memoryview[float]:
        """What the state says of every expert."""
        count = len(self._owner.experts)
        first, last = _FIXED + part * count, _FIXED + (part + 1) * count
        return memoryview(self.mixture._state)[first:last]  # type: ignore[return-value]  # its numbers are FP64

    def _scale_velocities(self, factor: float) -> None:
        """Bring the velocities of the router's copy from one measure to another."""
        if factor != 1.0:
            for position in range(len(self._networks[0].layers)):
                _cpu_backend().scale_values(self._natives[0].part(position, "velocity"), factor)

    def __enter__(self) -> Self:
        self._owner._forward_valid = False
        return self

    def __exit__(self, *_: object) -> None:
        """Take over what was learned, also where an error or Ctrl-C ended it."""
        owner, state, answered = self._owner, self.mixture._state, array("Q", map(int, self._every(_ANSWERED)))
        router, answers = self._networks[0], int(state[_ANSWERS]) - owner._step
        # The router learns how to mix several answers, who won a contest, and from rewards.
        guided = answers > 0 and (self._competing or owner._choice["kept"] > 1 or state[_MEMORY] != owner._memory)
        steps = self._natives[0]._counts[3], *map(int, self._every(_STEPS))
        self._scale_velocities(1.0 / self._pace)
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


def rows_of(owner: ExpertNetwork, inputs: Numbers, batch: SupportsIndex) -> tuple[Floats, int, int]:
    """The examples' inputs, flat, how many examples there are, and how many of them a batch takes."""
    seen, batch = flat(inputs, "inputs"), index(batch)
    examples, left = divmod(len(seen), owner._inputs)
    if batch < 1 or examples < 1 or left:
        raise ValueError("batch must be at least 1, and inputs whole rows")
    return seen, examples, min(batch, examples)


def fit(self: ExpertNetwork, inputs: Numbers, targets: Numbers, objective: Objective, *, eta: float, epochs: int = 1,
        batch: SupportsIndex = 32, explore: bool = False, shuffled: bool = True, seed: int = 0,
        patience: int | None = None, min_delta: float = 0.0) -> array[float]:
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
    seen, _, rows = rows_of(self, inputs, batch)
    with Loan(self, rows, eta) as loan:
        return loan.mixture._practise(seen, flat(targets, "targets"), objective, loan.step, epochs=epochs, explore=explore,
                                      shuffled=shuffled, seed=seed, patience=patience, min_delta=min_delta)

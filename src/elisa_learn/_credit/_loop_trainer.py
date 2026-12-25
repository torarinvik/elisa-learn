"""Networks that read their own outputs a step later."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from ._signal_trainer import SignalTrainer

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from typing_extensions import Unpack

    from .._network import MultilayerGLE
    from .._types import Floats, TrainerOptions


class LoopTrainer(SignalTrainer):
    """Teach a CPU network that keeps a state by reading its own outputs back.

    An input that is not a number is filled in: with the output that
    `feedback` maps it to, as it was one step before, or with zero where it
    has none. So an input that is always missing holds a state of the
    network's own, and one that is missing now and then carries on from what
    the network expected there. Credit is exact through all of it.
    """

    _gateable = _hands_back = False

    def __init__(self, network: MultilayerGLE, feedback: Mapping[int, int] | Iterable[tuple[int, int]],
                 **options: Unpack[TrainerOptions]) -> None:
        if network.device != "cpu" or options.get("credit", "reverse") != "reverse":
            raise ValueError("LoopTrainer reverses blocks on the CPU")
        super().__init__(network, **options)
        partners = [0] * self._inputs
        for place, output in dict(feedback).items():
            if not 0 <= place < self._inputs or not 0 <= output < self._outputs:
                raise ValueError("feedback maps inputs of the network to its outputs")
            partners[place] = output + 1
        self._partners = array("I", partners)

    def _has_memory(self) -> bool:
        return True

    @property
    def inputs(self) -> Floats:
        """The latest block's inputs, with the missing ones filled in."""
        return self._frames

    def room_for(self, rows: int) -> memoryview[float]:
        """A buffer for the inputs of as many rows, which forward() then fills in place. It holds anything at first."""
        steps, left = divmod(rows, self._batch)
        if left or not steps:
            raise ValueError(f"a block has whole steps of {self._batch} rows")
        shape = steps, self._batch
        run = self._room(shape, 0)
        if run is not self._run:
            self._take_up(run, shape, 0)
        return self._filled_in

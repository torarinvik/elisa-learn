"""Networks that read their own outputs a step later."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, TypedDict

from .._layers import _cpu_backend
from ._signal_trainer import SignalTrainer

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from typing_extensions import Self, Unpack

    from .._network import MultilayerGLE
    from .._types import Floats, LayerModel, LayerRecord, Lent, NetworkFrames, TrainerOptions


class _Loop(TypedDict):
    """Which output each input reads, one up and zero for none, and which inputs of the latest block were filled in."""
    partners: Lent
    filled: Lent


class LoopTrainer(SignalTrainer):
    """Teach a CPU network that keeps a state by reading its own outputs back.

    An input that is not a number is filled in: with the output that
    `feedback` maps it to, as it was one step before, or with zero where it
    has none. So an input that is always missing holds a state of the
    network's own, and one that is missing now and then carries on from what
    the network expected there. Credit is exact through all of it.
    """

    _gateable = False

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
        self._loop: _Loop = {"partners": self._partners, "filled": array("I")}

    def _start_over(self) -> None:
        super()._start_over()
        # The buffer that the latest block's inputs are in.
        self._own: memoryview[float] | None = None

    def on(self, network: MultilayerGLE) -> Self:
        trainer = super().on(network)
        trainer._loop = {**self._loop, "filled": array("I")}
        return trainer

    def _has_memory(self) -> bool:
        return True

    @property
    def inputs(self) -> Floats:
        """The latest block's inputs, with the missing ones filled in."""
        return self._frames

    def room_for(self, rows: int) -> memoryview[float]:
        """A buffer for the inputs of as many rows, which forward() then fills in place. It holds anything at first."""
        self._own = self._kept.take("inputs", rows * self._inputs)
        return self._own

    def _framed(self, inputs: NetworkFrames) -> tuple[Floats, tuple[int, int]]:
        frames, shape = super()._framed(inputs)
        own = self._own
        if own is None or frames is not own:
            own = self.room_for(len(frames) // self._inputs)
            own[:] = frames
        if len(self._loop["filled"]) != len(frames):
            self._loop["filled"] = array("I", bytes(4 * len(frames)))
        return own, shape

    def _run(self, records: list[LayerRecord], models: list[LayerModel]) -> bool:
        return _cpu_backend().run_loop(records, models, self._frames, self._loop, self._rates, self._block)

    def _reverse(self, records: list[LayerRecord], models: list[LayerModel], signals: Floats,
                 input_signals: Floats) -> bool:
        if input_signals:
            raise ValueError("a looping block has no signals at its inputs")
        assert self._gradients is not None  # backward() has made room for them
        return _cpu_backend().reverse_loop(records, models, self._frames, self._loop, self._rates, signals,
                                           self._gradients, self._block)

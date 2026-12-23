"""Networks that read their own outputs a step later."""

from __future__ import annotations

from array import array

from .._layers import _cpu_backend
from ._signal_trainer import SignalTrainer


class LoopTrainer(SignalTrainer):
    """Teach a CPU network that keeps a state by reading its own outputs back.

    An input that is not a number is filled in: with the output that
    `feedback` maps it to, as it was one step before, or with zero where it
    has none. So an input that is always missing holds a state of the
    network's own, and one that is missing now and then carries on from what
    the network expected there. Credit is exact through all of it.
    """

    _gateable = False

    def __init__(self, network, feedback, **options):
        if network.device != "cpu" or options.get("credit", "reverse") != "reverse":
            raise ValueError("LoopTrainer reverses blocks on the CPU")
        super().__init__(network, **options)
        partners = [0] * self._inputs
        for place, output in dict(feedback).items():
            if not 0 <= place < self._inputs or not 0 <= output < self._outputs:
                raise ValueError("feedback maps inputs of the network to its outputs")
            partners[place] = output + 1
        self._partners = array("I", partners)
        self._loop = dict(partners=self._partners, filled=array("I"))

    def _start_over(self):
        super()._start_over()
        # The buffer that the latest block's inputs are in.
        self._own = None

    def on(self, network):
        trainer = super().on(network)
        trainer._loop = dict(self._loop, filled=array("I"))
        return trainer

    def _has_memory(self):
        return True

    @property
    def inputs(self):
        """The latest block's inputs, with the missing ones filled in."""
        return self._frames

    def room_for(self, rows):
        """A buffer for the inputs of as many rows, which forward() then fills in place. It holds anything at first."""
        self._own = self._kept.take("inputs", rows * self._inputs)
        return self._own

    def _framed(self, inputs):
        frames, shape = super()._framed(inputs)
        if frames is not self._own:
            own = self.room_for(len(frames) // self._inputs)
            own[:] = frames
        if len(self._loop["filled"]) != len(frames):
            self._loop["filled"] = array("I", bytes(4 * len(frames)))
        return self._own, shape

    def _run(self, records, models):
        return _cpu_backend().run_loop(records, models, self._frames, self._loop, self._rates, self._block)

    def _reverse(self, records, models, signals, input_signals):
        if input_signals:
            raise ValueError("a looping block has no signals at its inputs")
        return _cpu_backend().reverse_loop(records, models, self._frames, self._loop, self._rates, signals,
                                           self._gradients, self._block)

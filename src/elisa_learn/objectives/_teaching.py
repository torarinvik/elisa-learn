"""The ways to teach a network from objectives, which the library takes in one call."""

from __future__ import annotations

from array import array
from ctypes import CFUNCTYPE, Structure, byref, c_double, c_float, c_uint64, c_void_p
from math import nan
from typing import TYPE_CHECKING, Final, Literal

from .._arguments import _step_parameters, _thread_count
from .._callers import refuse_own
from .._credit._buffers import frames_view, zeros
from .._credit._signal_trainer import _frames_of
from .._gpu_training._live_signals import _Block, _Rule
from .._library_binding import explained
from .._library_calls import choice, lend, quick
from .._network import MultilayerGLE
from .._owned import at_home

if TYPE_CHECKING:
    from .._types import NetworkFrames, Numbers
    from ._collection import Objectives
    from ._objective import Objective

# In the order in which the library numbers them.
METHODS: Final = ("reverse", "traces", "forward", "dynamics")
# What traces keep of themselves from step to step.
_DECAYS: Final = array("f", (0.9,))
_SETTING: Final = 11
_JUDGED: Final = CFUNCTYPE(c_double, c_void_p, c_void_p, c_void_p, c_uint64)


class _Judge(Structure):
    """`ElisaLearnJudge`."""

    _fields_ = [("context", c_void_p), ("judge", _JUDGED)]


def teach(network: MultilayerGLE, inputs: NetworkFrames, objectives: Objectives | Objective, *, eta: float, dt: float,
          tau_m: float, tau_r: float, method: Literal["reverse", "traces", "forward", "dynamics"] = "reverse",
          **buffers: Numbers) -> float:
    """Teach a CPU network one block of objectives by any way it can learn, and return their loss.

    "reverse" and "traces" teach as SignalTrainer does with that credit, and
    "forward" carries each weight's effect forward instead, for one hidden layer
    beneath an instantaneous linear one. These start the block from rest.
    "dynamics" goes on from where the network is and lets its own error neurons
    carry the signals, as run() does, so backward weights and time constants of
    the layers' own work too. Objectives find their other buffers, such as
    targets, among the keywords.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if network.device != "cpu":
        raise ValueError("teach() takes a CPU network")
    refuse_own(network, MultilayerGLE, ("run", "reset_state"), "the library runs the layers itself, so do your own work around teach()")
    _, dt, tau_m, tau_r, eta = _step_parameters(1, dt, tau_m, tau_r, eta)
    own, first, last = at_home(network).arrays(), network._layers[0], network._layers[-1]
    frames = _frames_of(inputs, first.batch, first.inputs, "inputs")
    if not len(frames):
        raise ValueError("inputs must contain at least one frame")
    steps = len(frames) // (first.batch * first.inputs)
    # Every layer's rates over the block. The last layer's end it.
    rates = zeros(steps * first.batch * sum(own.widths[1:]))
    answers = steps, first.batch, last.outputs
    shown = frames_view(rates, answers, offset=len(rates) - steps * first.batch * last.outputs)
    raised: list[BaseException] = []

    def judged(_: object, __: object, signals: int, count: int) -> float:
        try:
            room = (c_float * count).from_address(signals)
            return objectives.add(shown, memoryview(room).cast("B").cast("f"), **buffers)
        except BaseException as error:  # noqa: BLE001 - raised again once the library has returned
            raised.append(error)
            return nan

    loss = array("d", bytes(8))
    status = quick("credit_teach")(
        *lend(own._counts), *lend(own._cells), byref(_Rule(eta=eta)),
        byref(_Block(dt=dt, tau_m=tau_m, tau_r=tau_r, steps=steps, threads=_thread_count(None))), choice(METHODS.index(method)),
        *lend(_DECAYS), byref(_Judge(None, _JUDGED(judged))), *lend(frames), *lend(rates), *lend(loss))
    network._block_learner.continues = False
    if raised:
        raise raised[0]
    if status == _SETTING and method == "forward":
        raise ValueError("method='forward' needs one hidden layer beneath a linear layer whose tau_m and tau_r are dt")
    if status:
        raise ValueError(explained(status))
    return loss[0]

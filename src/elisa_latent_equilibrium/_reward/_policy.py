"""Policy-gradient learning from whole rollouts, on the CPU or a GPU."""

from __future__ import annotations

from array import array
from math import inf
from typing import NamedTuple

from .._arguments import _finite_fp32
from .._credit import SignalTrainer
from .._credit._buffers import Workspace, flat, frames_view, zeros
from .._layers import _cpu_backend, _sequence_buffer
from ._record import Record

_NOTHING, _NONE_ENDED = array("f"), b""


class PolicyReport(NamedTuple):
    """How one PolicyTrainer.learn() went.

    reward is what the environments gave per counted step, entropy how
    undecided the choices were, miss the mean squared error of the guesses of
    reward to come, and held the share of choices that clip held back.
    """

    reward: float
    entropy: float
    miss: float
    held: float


class PolicyTrainer:
    """Teach a network to act, from rollouts of as many environments as its batch.

    The network's last layer is linear, with one output for each action and
    one more that guesses the reward still to come. start() and step() give
    each environment's next action; learn() then teaches every layer from all
    the steps since start(), by exact credit through time.

    gamma discounts later rewards, and lambda_ from zero to one sets how far
    an action's credit looks past the next guess. entropy rewards undecided
    choices. clip keeps one learn() from changing any choice's probability by
    more than that share, so passes may then go over a rollout more than once.
    With continuing=True an environment goes on with another episode in its row
    after one ends; otherwise the rest of its row teaches nothing.
    """

    def __init__(self, network, *, dt, tau_m, tau_r, gamma=0.99, lambda_=0.95, entropy=0.01, value_weight=0.5,
                 clip=None, normalize=True, continuing=False, seed=0, **options):
        self.network = network
        self._trainer = SignalTrainer(network, dt=dt, tau_m=tau_m, tau_r=tau_r, **options)
        self._timing = self._trainer._timing
        self._environments, self._inputs = network._layers[0].batch, network._layers[0].inputs
        self._width = network._layers[-1].outputs
        if self._width < 2:
            raise ValueError("the last layer needs an output for each action and one more")
        for name, value in (("gamma", gamma), ("lambda_", lambda_)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        self._aims = dict(gamma=gamma, reach=lambda_, entropy=_finite_fp32(entropy, "entropy"),
                          guess=_finite_fp32(value_weight, "value_weight"), even=bool(normalize),
                          limit=0.0 if clip is None else _finite_fp32(clip, "clip"), continuing=bool(continuing))
        self._drawn = 0
        # How one step runs on the CPU.
        self._moment = dict(self._timing, batch=self._environments, steps=1, elapsed=_NOTHING, gates=_NOTHING,
                            threads=self._trainer._threads, fresh=False) if network.device == "cpu" else None
        widths = [layer.outputs for layer in network._layers] if self._moment is not None else []
        self._record = Record(self._environments, self._inputs, widths, seed)
        # How many frames the rollout has so far, and how many the one before had.
        self._frames, self._room, self._space = 0, 0, Workspace()

    @property
    def actions(self):
        """How many actions there are to choose from."""
        return self._width - 1

    @property
    def steps(self):
        """How many steps the rollout has so far."""
        return max(self._frames - 1, 0)

    def start(self, observations):
        """Begin a rollout from rest with one observation for each environment, and return their first actions."""
        self._record.start(self._room)
        self._frames, self._ran, self._alone = 0, self.network._steps, True
        if self._moment is None:
            self.network.reset_state()
        else:
            self._moment["fresh"], self.network._block_learner.continues = True, False
            self._weights = self._space.take("weights", sum((layer.inputs + 1) * layer.outputs
                                                            for layer in self.network._layers))
            _cpu_backend().read_parameters(self._bindings()[0], self._weights)
        return self._act(observations, _NOTHING, _NONE_ENDED, _NOTHING)

    def step(self, rewards, observations, terminated=None, *, elapsed=None):
        """Take in what the actions led to, and return each environment's next action.

        terminated marks the environments whose episodes ended with this
        reward. elapsed gives how many discounted steps each reward took.
        """
        if not self._frames:
            raise RuntimeError("call start() first")
        rows, given = self._environments, flat(rewards, "rewards")
        ended = _NONE_ENDED if terminated is None else bytes(map(bool, terminated))
        lengths = _NOTHING if elapsed is None else flat(elapsed, "elapsed")
        if (len(given) != rows or terminated is not None and len(ended) != rows
                or elapsed is not None and len(lengths) != rows):
            raise ValueError("rewards, terminated and elapsed need one value for each environment")
        return self._act(observations, given, ended, lengths)

    def _act(self, observations, rewards, ended, elapsed):
        """Choose for what the environments show now, and record what came of the choices before."""
        flat_already = type(observations) is array and observations.typecode == "f"
        seen = observations if flat_already else _sequence_buffer(
            observations if hasattr(observations, "shape") else [observations], self._environments, self._inputs,
            "observations")
        if len(seen) != self._environments * self._inputs:
            raise ValueError("observations must be one frame")
        record, network, step, rows = self._record, self.network, self._frames, self._environments
        if step == record.room:
            record.grow()
        if self._moment is None:
            fits = _cpu_backend().note_actions(record.buffers, self._gpu_rates(seen), seen, rewards, ended, elapsed,
                                               step, self._drawn, rows)
        else:
            self._alone = self._alone and network._steps == self._ran
            fits = _cpu_backend().act(*self._bindings(), record.buffers, seen, rewards, ended, elapsed, step,
                                      self._drawn, self._moment)
            if not step:
                self._moment["fresh"] = False
            network._steps = self._ran = network._steps + 1
        if not fits:
            raise ValueError("observations must match the network")
        self._drawn += 1
        self._frames += 1
        actions = array("I")
        actions.frombytes(record.buffers["actions"][step * rows:(step + 1) * rows].cast("B"))
        return actions

    def _bindings(self):
        return self.network._cpu_bindings(self._timing["dt"])

    def _gpu_rates(self, seen):
        shape = 1, self._environments
        silence = frames_view(zeros(self._environments * self._width), (*shape, self._width))
        rates = self.network.run(frames_view(seen, (*shape, self._inputs)), silence, eta=0.0, record_layer=-1,
                                 **self._timing)
        return memoryview(rates).cast("B").cast("f")

    def learn(self, eta, *, passes=1):
        """Teach the network from the rollout since start(), which then must be called again."""
        steps, rows = self.steps, self._environments
        if not steps:
            raise RuntimeError("start() and step() a rollout first")
        backend, trainer = _cpu_backend(), self._trainer
        rollout = {name: self._record.first(name, steps) for name in ("actions", "rewards", "ended", "elapsed")}
        rollout["batch"] = rows
        judged = [self._space.take(name, steps * rows) for name in ("advantages", "returns", "counts")]
        chances, found, counted = self._record.first("chances", steps), array("d", bytes(32)), 0
        for turn in range(int(passes)):
            if turn or not self._remembered():
                trainer.forward(self._shown())
            rollout["rates"] = trainer._answers
            if not turn:
                counted = backend.judge_rollout(rollout, self._aims, *judged)
            if not counted or not backend.teach_rollout(rollout, self._aims, *judged, chances, found,
                                                        trainer.signals):
                raise ValueError("the rollout must match the network")
            trainer.learn(eta)
        self._frames, self._room = 0, self._frames
        return PolicyReport(*found)

    def _shown(self):
        return frames_view(self._record.first("observations", self._frames),
                           (self._frames, self._environments, self._inputs))

    def _remembered(self):
        """Take what the network made of the rollout as it acted, if it has not run or changed meanwhile."""
        if self._moment is None or self._trainer._credit != "reverse":
            return False
        if not self._alone or self.network._steps != self._ran:
            return False
        if _cpu_backend().limit_change(self._bindings()[0], self._weights, inf):
            return False
        self._trainer._take_up(self._record.first("observations", self._frames), (self._frames, self._environments),
                               self._record.rates(self._frames))
        return True

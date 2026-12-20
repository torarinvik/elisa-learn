"""Networks without memory that read any number of rows at once."""

from __future__ import annotations

from array import array
from operator import index

from .._layers import _cpu_backend
from .._workflow import _min_delta
from ._buffers import flat
from ._signal_trainer import SignalTrainer

_PACE = "eta", "weight_keep", "momentum", "nesterov", "adam"


class RowTrainer(SignalTrainer):
    """Teach a CPU network that answers each row of its inputs on its own.

    Its membranes settle at once. There may be any number of rows, whatever
    the network's batch, and a signal's share of the gradient is the mean
    over them.
    """

    def __init__(self, network, **options):
        if network.device != "cpu":
            raise ValueError("RowTrainer teaches networks on the CPU")
        super().__init__(network, dt=1.0, tau_m=1.0, tau_r=1.0, **options)

    def _start_over(self):
        super()._start_over()
        if self._has_memory():
            raise ValueError("RowTrainer teaches networks whose layers have no time constants of their own")
        # What the latest signals were multiplied by, as step() divides every gradient by the network's batch.
        self._share = 1.0

    @property
    def work(self):
        """How many weights an answer takes."""
        return sum(layer.inputs * layer.outputs for layer in self.network._layers)

    def _framed(self, inputs):
        frames = flat(inputs, "inputs")
        if not len(frames) or len(frames) % self._inputs:
            raise ValueError("inputs must be whole rows")
        return frames, (1, len(frames) // self._inputs)

    def rows(self, inputs, *, gates=None):
        """Answer rows of inputs, flat, and return the outputs' rows, flat. signals is then as long.

        inputs and gates are as forward() takes them, and the answers are
        live, as its rates are.
        """
        self._run_block(inputs, True, None, gates)
        return self._answers

    @property
    def _gate_signal_scale(self):
        return 1.0 / self._share

    def gate_signals(self, layer):
        signals = super().gate_signals(layer)
        _cpu_backend().scale_values(signals, self._gate_signal_scale)
        return signals

    def backward(self, signals=None, *, input_signals=False, over=None):
        """Add the rows' gradient for `signals`, the trainer's own by default, without moving a weight yet.

        It is the mean over the rows, or their sum divided by `over`. With
        input_signals=True, return what the signals ask of each row's
        inputs, flat, for whatever made those to learn from, or give a flat
        FP32 buffer for it.
        """
        if self.signals is None:
            raise RuntimeError("run rows() first")
        given = self.signals if signals is None else flat(signals, "signals")
        if len(given) != len(self.signals):
            raise ValueError("signals must match the rows' outputs")
        self._share = self._batch / (self._shape[1] if over is None else over)
        asked = self._kept.take("signals", len(given))
        _cpu_backend().copy_scaled(given, asked, self._share)
        below = super().backward(asked, input_signals=input_signals)
        if below is not None:
            _cpu_backend().scale_values(below, 1.0 / self._share)
        return below

    def fit(self, inputs, targets, objective, *, eta, epochs=1, batch=32, shuffled=True, seed=0,
            patience=None, min_delta=0.0):
        """Learn from many examples in one call, and return each epoch's mean loss.

        Every step learns from `batch` of the rows in `inputs`, and an epoch
        goes through all of them, in a new order each time. objective is one
        of elisa_learn.objectives that compares outputs with
        what they should have been, which `targets` gives for every row.
        Stop after `patience` epochs without improving the best training
        loss by more than `min_delta`. Keep the last completed epoch.
        """
        goal, inputs, targets = objective._goal(), flat(inputs, "inputs"), flat(targets, "targets")
        examples, left = divmod(len(inputs), self._inputs)
        epochs, batch = index(epochs), index(batch)
        if min(epochs, batch) < 1:
            raise ValueError("epochs and batch must be at least 1")
        if self._credit != "reverse":
            raise ValueError("fit() reverses its blocks, so it takes credit='reverse'")
        min_delta = _min_delta(min_delta)
        if patience is not None:
            patience = index(patience)
            if patience < 1:
                raise ValueError("patience must be at least 1")
        network, pace, losses = self.network, self._pace(eta), array("d", bytes(8 * epochs))
        practice = dict(rows=min(batch, examples), count=self._batch, shuffled=bool(shuffled), seed=seed,
                        threads=self._threads)
        if left:
            raise ValueError("inputs must be whole rows")
        backend = _cpu_backend()
        args = (*network._cpu_bindings(self._timing["dt"]), inputs, targets, goal, practice, dict(zip(_PACE, pace)), losses)
        if patience is None or patience >= epochs:
            completed = epochs if backend.practise(*args) else None
        else:
            completed = backend.practise_until(*args, patience, min_delta)
        if completed is None:
            raise ValueError("inputs and targets must be whole rows that match the network and the objective")
        del losses[completed:]
        steps = completed * -(-examples // practice["rows"])
        network._steps += steps
        network._adam_steps += steps * pace[-1]["stepping"]
        return losses

    def rows_native(self, predict, *args):
        """Run a trusted native prediction loop with borrowed layers, models and thread count.

        The loop can update activations but must leave parameters and optimizer state unchanged.
        """
        network = self.network
        result = predict(*network._cpu_bindings(self._timing["dt"]), self._threads, *args)
        network._steps += 1
        network._block_learner.continues = False
        return result

    def fit_native(self, train, *args, eta, steps):
        """Call a trusted native row loop once with the network and optimizer.

        train(layers, models, pace, count, threads, steps, *args) must validate
        before updating, perform exactly steps updates and return its result.
        It borrows the buffers exclusively for this call. See docs/signals.md.
        """
        steps = index(steps)
        if steps < 1 or self._credit != "reverse":
            raise ValueError("native row training requires positive steps and reverse credit")
        network, pace = self.network, self._pace(eta)
        result = train(*network._cpu_bindings(self._timing["dt"]), dict(zip(_PACE, pace)),
                       self._batch, self._threads, steps, *args)
        network._steps += steps
        network._block_learner.continues = False
        network._adam_steps += steps * pace[-1]["stepping"]
        return result

    def _taken(self, signals):
        return signals

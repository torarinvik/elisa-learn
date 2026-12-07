"""Actor and critic heads that step many environments in one native call."""

from __future__ import annotations

import sys
from array import array
from functools import partial
from operator import index

from ._actor_critic import _learning_rate, _unit_interval
from ._arguments import _step_parameters, _thread_count

_package = sys.modules[__package__]
_SEEDS = 2**32


def _zeros(code, size):
    return array(code, [0]) * size


def _lent(values, code):
    """A flat buffer of native `code` values as it is, or None where the values need converting."""
    try:
        view = memoryview(values)
    except TypeError:
        return None
    return view if view.format == code and view.ndim == 1 and view.c_contiguous and len(view) else None


class BatchActorCritic:
    """Learn discrete actions in many environments at once from a frozen CPU MultilayerGLE.

    The network is copied to one row per environment. All rows share two
    linear heads with biases, which start at zero, and each row keeps its
    own activity and eligibility traces. Elisa advances every row, applies
    the TD(lambda) updates in row order, and draws the next actions in one
    call, so the cost in Python does not grow with the number of rows.
    threads caps how many threads wide layers spread over.
    """

    def __init__(self, model, actions, environments, *, dt, tau_m, tau_r, actor_learning_rate,
                 critic_learning_rate, gamma=0.99, lambda_actor=0.0, lambda_critic=0.0, record_layer=-2, seed=0,
                 threads=None):
        actions, rows, record_layer, seed = map(index, (actions, environments, record_layer, seed))
        if min(actions, rows) < 1:
            raise ValueError("actions and environments must be positive")
        if type(model) is not _package.MultilayerGLE or model.device != "cpu":
            raise ValueError("BatchActorCritic expects a CPU MultilayerGLE")
        layer_count = len(model._layers)
        if not -layer_count <= record_layer < layer_count - 1 or record_layer == -1:
            raise ValueError("record_layer must select a hidden layer")
        if not 0 <= seed < _SEEDS:
            raise ValueError("seed must be a nonnegative 32-bit integer")
        _step_parameters(1, dt, tau_m, tau_r, 0.0)
        self._backend = _package._cpu_backend()
        if not hasattr(self._backend, "step_actor_batch"):
            raise RuntimeError("rebuild the CPU extension for batched actor-critic steps")
        gamma = _unit_interval(gamma, "gamma")
        # The agent alone holds this copy, so its buffers are checked and bound once.
        self._model = model.with_batch(rows)
        self._step = partial(self._backend.step_actor_batch, *self._model._cpu_bindings(dt))
        self._seen = self._frames = None
        self._rows, self._actions = rows, actions
        self._inputs = model._layers[0].inputs
        width = model._layers[record_layer].outputs + 1
        self._width = width
        self._observation = dict(layer=record_layer % layer_count, threads=_thread_count(threads),
                                 dt=dt, tau_m=tau_m, tau_r=tau_r)
        self._rates = dict(gamma=gamma, actor_decay=gamma * _unit_interval(lambda_actor, "lambda_actor"),
                           critic_decay=gamma * _unit_interval(lambda_critic, "lambda_critic"),
                           actor_rate=_learning_rate(actor_learning_rate, "actor_learning_rate"),
                           critic_rate=_learning_rate(critic_learning_rate, "critic_learning_rate"))
        self._heads = dict(actor=_zeros("d", actions * width), critic=_zeros("d", width),
                           actor_trace=_zeros("d", rows * actions * width), critic_trace=_zeros("d", rows * width))
        self._batch = dict(features=_zeros("d", rows * width), next_features=_zeros("d", rows * width),
                           probabilities=_zeros("d", rows * actions), actions=_zeros("I", rows),
                           errors=_zeros("d", rows), menu=array("I", range(actions)))
        self._none = array("d"), array("I")
        self._feedback = dict(rewards=self._none[0], terminated=self._none[1], pending=False, seed=seed, step=0)
        self._chosen = memoryview(self._batch["actions"]).toreadonly()
        self._errors = memoryview(self._batch["errors"]).toreadonly()

    @property
    def actor_weights(self):
        """One row of actor weights per action, each ending in its bias."""
        actor, width = self._heads["actor"], self._width
        return tuple(tuple(actor[start:start + width]) for start in range(0, len(actor), width))

    @property
    def critic_weights(self):
        """The critic's weights, with the bias in the final position."""
        return tuple(self._heads["critic"])

    @property
    def actions(self):
        """Each environment's pending action, as a live read-only view of unsigned integers."""
        return self._chosen

    @property
    def probabilities(self):
        """The policy each pending action was drawn from, as a live read-only (environments, actions) view."""
        return memoryview(self._batch["probabilities"]).cast("B").cast("d", (self._rows, self._actions)).toreadonly()

    def start(self, observations):
        """Begin a new episode in every environment and return each one's first action.

        Observations have shape (steps, environments, width). Pass one packed
        FP32 buffer to avoid copying.
        """
        self._model.reset_state()
        for name in ("actor_trace", "critic_trace"):
            trace = self._heads[name]
            trace[:] = _zeros("d", len(trace))
        feedback = self._feedback
        feedback["rewards"], feedback["terminated"] = self._none
        feedback["pending"] = False
        self._run(observations)
        feedback["pending"] = True
        return self._chosen

    def step(self, rewards, observations, terminated=None):
        """Credit every pending action, choose the next ones, and return the TD errors.

        Give one reward per environment. A flat buffer of doubles, such as
        an array or a NumPy array, is read without copying, as is a buffer
        of unsigned integers for `terminated`. Where `terminated` is true the episode ended: the update
        does not bootstrap, the row starts from rest, and its observation
        is the first of a new episode. Elsewhere the observation follows
        the action. The returned errors are a live read-only view.
        """
        feedback = self._feedback
        if not feedback["pending"]:
            raise RuntimeError("start() the environments before stepping them")
        feedback["rewards"] = _lent(rewards, "d") or array("d", rewards)
        if terminated is None:
            feedback["terminated"] = self._none[1]
        else:
            feedback["terminated"] = _lent(terminated, "I") or array("I", map(bool, terminated))
        self._run(observations)
        return self._errors

    def _run(self, observations):
        model, feedback = self._model, self._feedback
        if observations is self._seen:
            frames, steps = self._frames
        else:
            frames = _package._sequence_buffer(observations, self._rows, self._inputs, "observations")
            steps = len(frames) // (self._rows * self._inputs)
            # A view of immutable bytes holds the same frames whenever the same object returns.
            if type(frames) is memoryview:
                self._seen, self._frames = observations, (frames, steps)
        if not self._step(frames, self._observation, self._heads, self._batch, feedback, self._rates):
            raise ValueError("observations, rewards and terminated must match the environments, "
                             "with finite rewards and action probabilities")
        feedback["step"] = (feedback["step"] + 1) % _SEEDS
        model._steps += steps
        model._block_learner.continues = False

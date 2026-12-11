"""State and buffer bindings for the native CPU actor–critic operations."""

from array import array
from math import isnan

from ._arguments import _thread_count

_EMPTY = array("d")
_EMPTY_FRAMES = array("f")


def _double(values):
    return values if type(values) is array and values.typecode == "d" else array("d", values)


def _zero(size):
    return array("d", [0.0]) * size


class NativeActor:
    def __init__(self, backend, actions, hidden, actor_width, shared, layer, timing, rates, hidden_rate=0.0,
                 hidden_decay=0.0):
        self._backend = backend
        self._shared = shared
        self._width = actor_width
        self._actions = actions
        self._readout = _zero(actor_width * (1 if shared else actions))
        self._critic = _zero(hidden + 1)
        self._all_actions = tuple(range(actions))
        self._whole_menu = array("I", self._all_actions)
        self._forced = {}
        self._observation = dict(layer=layer, threads=_thread_count(None), **timing)
        self._dt = timing["dt"]
        self._rates = rates
        self._hidden_rate = hidden_rate
        self._hidden_decay = hidden_decay

    @classmethod
    def built(cls, *configuration):
        from . import _cpu_backend

        try:
            backend = _cpu_backend()
        except RuntimeError:
            return None
        return cls(backend, *configuration) if hasattr(backend, "observe_actor_reward") else None

    @property
    def actor_weights(self):
        return tuple(tuple(self._readout[start:start + self._width])
                     for start in range(0, len(self._readout), self._width))

    @property
    def critic_weights(self):
        return tuple(self._critic)

    def environment(self):
        return dict(actor=self._readout, critic=self._critic,
                    actor_trace=_zero(len(self._readout)), critic_trace=_zero(len(self._critic)))

    @staticmethod
    def hidden_credit(layer):
        """What one environment keeps to credit the hidden layer it reads, starting from rest."""
        values = layer.inputs + 1
        return dict(membrane=_zero(values), prospective=_zero(values), eligibility=_zero(layer.outputs * values))

    def credit_choice(self, state):
        """Add the pending choice to the traces of the hidden weights it came from."""
        features, decision, _, probabilities = state.pending
        choice = dict(features=features, probabilities=probabilities, action=decision.action)
        records, models = self._bindings(state)
        if not self._backend.credit_hidden_choice(records, models, self._readout, choice, state.hidden,
                                                  self._hidden_decay):
            raise ValueError("the hidden layer must keep the shape and time constants it had when learning began")

    def evaluate(self, features, available, effects, draw=0.0, *, credit=False):
        if len(available) == 1:
            action = available[0]
            if action not in self._forced:
                probabilities = _zero(self._actions)
                probabilities[action] = 1.0
                self._forced[action] = probabilities
            return action, self._forced[action], _EMPTY
        options = self._whole_menu if available == self._all_actions else array("I", available)
        rows = _EMPTY if effects is None else array("d", (value for row in effects for value in row))
        probabilities = _zero(self._actions)
        gradient = _zero(self._width) if credit and effects is not None else _EMPTY
        action = self._backend.actor_policy(self._readout, _double(features), rows, options, probabilities, gradient, draw)
        if action < 0:
            raise FloatingPointError("the actor could not form finite action probabilities")
        return action, probabilities, gradient

    @staticmethod
    def can_advance(model):
        from . import MultilayerGLE

        return (type(model) is MultilayerGLE and model.device == "cpu"
                and "run" not in vars(model) and "reset_state" not in vars(model))

    def advance(self, state, inputs, effect_layer):
        records, models, frames, steps = self._frames(state, inputs)
        features = _zero(len(self._critic))
        if state.hidden is None:
            observed = self._backend.observe_actor(records, models, frames, self._observation, features)
        else:
            observed = self._backend.observe_hidden_actor(records, models, frames, self._observation, state.hidden,
                                                          features)
        if not observed:
            raise ValueError("state and observation buffers must match layer dimensions")
        self._advanced(state.model, steps)
        return features, self.effects(state.model, effect_layer)

    def reward(self, state, reward, terminated, truncated, next_activity):
        transition = self._transition(state, reward, terminated, truncated,
                                      _EMPTY if next_activity is None else _double(next_activity[0]))
        return self._backend.actor_reward(state.heads, transition, self._rates)

    def advance_reward(self, state, inputs, reward, terminated, truncated, effect_layer):
        if terminated:
            records, models = self._bindings(state)
            frames, steps, next_features = _EMPTY_FRAMES, 0, _EMPTY
        else:
            records, models, frames, steps = self._frames(state, inputs)
            next_features = _zero(len(self._critic))
        transition = self._transition(state, reward, terminated, truncated, next_features)
        arguments = records, models, frames, self._observation, state.heads, transition, self._rates
        delta = (self._backend.observe_actor_reward(*arguments) if state.hidden is None
                 else self._backend.observe_hidden_actor_reward(*arguments, state.hidden, self._hidden_rate))
        if isnan(delta):
            raise ValueError("state and observation buffers must match layer dimensions and give a defined TD error")
        self._advanced(state.model, steps)
        following = None if terminated or truncated else (next_features, self.effects(state.model, effect_layer))
        return delta, following

    def _transition(self, state, reward, terminated, truncated, next_features):
        features, decision, gradient, probabilities = state.pending
        return dict(features=features, next_features=next_features, probabilities=probabilities,
                    effect_gradient=gradient, action=decision.action, reward=reward, shared=self._shared,
                    terminated=bool(terminated), clear=bool(terminated or truncated))

    def _bindings(self, state):
        return state.model._cpu_bindings(self._dt)

    def _frames(self, state, inputs):
        from . import _sequence_buffer

        first = state.model._layers[0]
        frames = _sequence_buffer(inputs, 1, first.inputs, "inputs")
        if not frames:
            raise ValueError("inputs must contain at least one frame")
        return (*self._bindings(state), frames, len(frames) // first.inputs)

    @staticmethod
    def _advanced(model, steps):
        model._steps += steps
        model._block_learner.continues = False

    @staticmethod
    def effects(model, effect_layer):
        return None if effect_layer is None else tuple(model._layers[effect_layer].rates)

"""State and buffer bindings for the native CPU actor–critic operations."""

from array import array
from math import isnan
from operator import attrgetter

from ._arguments import _thread_count

_EMPTY = array("d")
_EMPTY_FRAMES = array("f")


def _double(values):
    return values if type(values) is array and values.typecode == "d" else array("d", values)


def _zero(size):
    return array("d", [0.0]) * size


class NativeActor:
    def __init__(self, backend, actions, hidden, actor_width, shared, layer, timing, rates):
        from . import _MODEL_FIELDS, _MODEL_PARTS, _STATE_FIELDS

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
        self._layout_values = attrgetter("batch", "inputs", "outputs", "activation", "eta_scale")
        self._buffers = attrgetter(*dict.fromkeys(_STATE_FIELDS + tuple(
            name for name in _MODEL_FIELDS + _MODEL_PARTS if name not in ("activation", "eta_scale"))))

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
        if not self._backend.observe_actor(records, models, frames, self._observation, features):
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
        delta = self._backend.observe_actor_reward(records, models, frames, self._observation,
                                                   state.heads, transition, self._rates)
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
        from . import _record

        model = state.model
        signature = tuple((self._layout_values(layer), tuple(map(id, self._buffers(layer)))) for layer in model._layers)
        if state.layout is None or state.layout[0] != signature:
            records = [_record(layer, buffers) for layer, buffers in zip(model._layers, model._validated_state())]
            state.layout = signature, records, model._models(self._dt)
        return state.layout[1:]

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

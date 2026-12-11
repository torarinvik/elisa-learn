"""State and buffer bindings for the native CPU actor–critic operations."""

from array import array
from math import isnan

from .._arguments import _thread_count
from .._layers import _cpu_backend, _sequence_buffer
from .._network import MultilayerGLE

_EMPTY = array("d")
_EMPTY_FRAMES = array("f")


def _double(values):
    return values if type(values) is array and values.typecode == "d" else array("d", values)


def _zero(size):
    return array("d", [0.0]) * size


def hidden_credit(layers, rows, *, rate, limit, gamma, trace_decay):
    """What `rows` environments keep to credit the hidden layers beneath a policy, starting from rest."""
    inputs = sum(layer.inputs + 1 for layer in layers)
    parameters = sum((layer.inputs + 1) * layer.outputs for layer in layers)
    membrane, prospective, eligibility = (array("f", bytes(4 * rows * size)) for size in (inputs, inputs, parameters))
    return dict(membrane=membrane, prospective=prospective, eligibility=eligibility, top=len(layers) - 1, rate=rate,
                limit=limit, gamma=gamma, trace_decay=trace_decay)


def creditable(layers):
    """Whether rewards can teach these layers: their neurons share their time constants and answer alone."""
    return all(layer.tau_m is None and layer.tau_r is None and layer.activation != "softmax" for layer in layers)


class NativeActor:
    def __init__(self, backend, actions, hidden, actor_width, shared, layer, timing, rates, critics):
        self._backend = backend
        self._features = hidden + 1
        self._critics = critics
        self.errors = _zero(len(critics))
        self._shared = shared
        self._width = actor_width
        self._actions = actions
        self._readout = _zero(actor_width * (1 if shared else actions))
        self._critic = _zero(len(critics) * self._features)
        self._all_actions = tuple(range(actions))
        self._whole_menu = array("I", self._all_actions)
        self._forced = {}
        self._observation = dict(layer=layer, threads=_thread_count(None), **timing)
        self._dt = timing["dt"]
        self._rates = {**rates, **critics.settings}

    @classmethod
    def built(cls, *configuration):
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
        return self.critic(0)

    def critic(self, position):
        """The weights of critic number `position`, with the bias last."""
        return tuple(self._critic[position * self._features:(position + 1) * self._features])

    def environment(self):
        return dict(actor=self._readout, critic=self._critic,
                    actor_trace=_zero(len(self._readout)), critic_trace=_zero(len(self._critic)))

    def credit_choice(self, state):
        """Add the pending choice to the traces of the hidden weights it came from."""
        _, decision, _, probabilities = state.pending
        choice = dict(probabilities=probabilities, actions=array("I", (decision.action,)),
                      elapsed=array("d", (state.elapsed,)), shared=self._shared)
        records, models = self._bindings(state)
        if not self._backend.credit_hidden_choice(records, models, self._readout, choice, state.hidden):
            raise ValueError("the hidden layers must keep the shape and time constants they had when learning began")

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
        return (type(model) is MultilayerGLE and model.device == "cpu"
                and "run" not in vars(model) and "reset_state" not in vars(model))

    def advance(self, state, inputs, effect_layer):
        records, models, frames, steps = self._frames(state, inputs)
        features = _zero(self._features)
        if state.hidden is None:
            observed = self._backend.observe_actor(records, models, frames, self._observation, features)
        else:
            observed = self._backend.observe_hidden_actor(records, models, frames, self._observation, state.hidden,
                                                          features)
        if not observed:
            raise ValueError("state and observation buffers must match layer dimensions")
        self._advanced(state.model, steps)
        return features, self.effects(state.model, effect_layer)

    def reward(self, state, rewards, terminated, truncated, next_activity):
        transition = self._transition(state, rewards, terminated, truncated,
                                      _EMPTY if next_activity is None else _double(next_activity[0]))
        return self._backend.actor_reward(state.heads, transition, self._rates)

    def advance_reward(self, state, inputs, rewards, terminated, truncated, effect_layer):
        if terminated:
            records, models = self._bindings(state)
            frames, steps, next_features = _EMPTY_FRAMES, 0, _EMPTY
        else:
            records, models, frames, steps = self._frames(state, inputs)
            next_features = _zero(self._features)
        transition = self._transition(state, rewards, terminated, truncated, next_features)
        arguments = records, models, frames, self._observation, state.heads, transition, self._rates
        delta = (self._backend.observe_actor_reward(*arguments) if state.hidden is None
                 else self._backend.observe_hidden_actor_reward(*arguments, state.hidden))
        if isnan(delta):
            raise ValueError("state and observation buffers must match layer dimensions and give a defined TD error")
        self._advanced(state.model, steps)
        following = None if terminated or truncated else (next_features, self.effects(state.model, effect_layer))
        return delta, following

    def learn_from(self, state, errors, elapsed, clear):
        learned = self._backend.learn_from_errors(state.heads, self._rates, errors, elapsed, clear)
        if learned and state.hidden is not None:
            weights = self._critics.settings["critic_weight"]
            learned = self._backend.learn_hidden_from_error(
                *self._bindings(state), state.hidden, sum(map(float.__mul__, weights, errors)), elapsed, clear)
        if not learned:
            raise ValueError("the learner must keep the shape it had when learning began")

    def keep_activity(self, state, share):
        """Let only a share of the network's activity last."""
        activity = [layer.soma for layer in state.model._layers]
        if state.hidden is not None:
            activity += state.hidden["membrane"], state.hidden["prospective"]
        for values in activity:
            self._backend.scale_values(values, share)

    def _transition(self, state, rewards, terminated, truncated, next_features):
        features, decision, gradient, probabilities = state.pending
        return dict(features=features, next_features=next_features, probabilities=probabilities,
                    effect_gradient=gradient, action=decision.action, rewards=rewards, errors=self.errors,
                    elapsed=state.elapsed, shared=self._shared,
                    terminated=bool(terminated), clear=bool(terminated or truncated))

    def _bindings(self, state):
        return state.model._cpu_bindings(self._dt)

    def _frames(self, state, inputs):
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

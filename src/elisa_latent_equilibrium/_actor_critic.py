"""TD(lambda) action and value heads for a latent-equilibrium network, and credit for the hidden layer they read."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite
from operator import index
from random import Random
from typing import NamedTuple

from ._arguments import _step_parameters
from ._native_actor import NativeActor


class ActionDecision(NamedTuple):
    """The sampled action and its policy's probabilities in action-index order."""

    action: int
    probabilities: tuple[float, ...]


@dataclass
class _Environment:
    model: object
    actor_trace: tuple
    critic_trace: tuple
    pending: tuple | None = None
    next_activity: tuple | None = None
    heads: dict | None = None
    hidden: dict | None = None


def _unit_interval(value, name):
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def _learning_rate(value, name):
    value = float(value)
    if not isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _dot(weights, features):
    return sum(weight * feature for weight, feature in zip(weights, features))


def _trace(previous, gradient, decay):
    return tuple(decay * old + new for old, new in zip(previous, gradient))


def _step(weights, trace, gain):
    return tuple(weight + gain * eligibility for weight, eligibility in zip(weights, trace))


class ActorCritic:
    """Learn discrete actions from rewards using the rates of a MultilayerGLE.

    Each environment has independent network activity and eligibility traces.
    The supplied batch-one model serves environment zero. Additional environments
    start from rest with copies of its network parameters. Two linear heads with
    biases are shared by all environments and start at zero.

    The network stays as it is unless hidden_learning_rate is positive. Rewards
    then also teach the weights and biases of the hidden layer, shared by all
    environments, through which the actor made its choices.
    """

    def __init__(self, model, actions, *, dt, tau_m, tau_r, actor_learning_rate, critic_learning_rate,
                 gamma=0.99, lambda_actor=0.0, lambda_critic=0.0, record_layer=-2, block=None,
                 environments=1, seed=0, action_features=None, action_feature_width=None,
                 hidden_learning_rate=0.0, lambda_hidden=0.0):
        actions, environments, record_layer = map(index, (actions, environments, record_layer))
        if min(actions, environments) < 1:
            raise ValueError("actions and environments must be positive")
        if model._layers[0].batch != 1:
            raise ValueError("ActorCritic expects a batch-one model")
        layer_count = len(model._layers)
        if not -layer_count <= record_layer < layer_count - 1 or record_layer == -1:
            raise ValueError("record_layer must select a hidden layer")
        if block is not None:
            block = index(block)
            if block < 1 or model.device == "cpu":
                raise ValueError("block must be positive and requires a GPU backend")
        _step_parameters(1, dt, tau_m, tau_r, 0.0)
        self._timing = dict(dt=dt, tau_m=tau_m, tau_r=tau_r)
        self._record_layer = record_layer
        self._block = block
        self._width = model._layers[record_layer].outputs
        self._actions = actions
        self._all_actions = tuple(range(actions))
        self._random = Random(seed)
        self._gamma = _unit_interval(gamma, "gamma")
        self._actor_decay = self._gamma * _unit_interval(lambda_actor, "lambda_actor")
        self._critic_decay = self._gamma * _unit_interval(lambda_critic, "lambda_critic")
        self._actor_rate = _learning_rate(actor_learning_rate, "actor_learning_rate")
        self._critic_rate = _learning_rate(critic_learning_rate, "critic_learning_rate")
        self._zero_critic = (0.0,) * (self._width + 1)
        self._action_feature_layer = None
        self._action_features = None
        if action_features is None:
            if action_feature_width is not None:
                raise ValueError("action_feature_width requires action_features")
            self._zero_actor = (self._zero_critic,) * actions
        elif callable(action_features):
            if action_feature_width is None or index(action_feature_width) < 1:
                raise ValueError("a callable action_features requires positive action_feature_width")
            self._action_features = action_features
            self._zero_actor = ((0.0,) * index(action_feature_width),)
        else:
            layer = index(action_features)
            if model.device != "cpu" or not -layer_count <= layer < layer_count:
                raise ValueError("an action feature layer must select a layer of a CPU network")
            width, remainder = divmod(model._layers[layer].outputs, actions)
            if width < 1 or remainder or (action_feature_width is not None and index(action_feature_width) != width):
                raise ValueError("the action feature layer must emit one equal-width vector per action")
            self._action_feature_layer = layer
            self._zero_actor = ((0.0,) * width,)
        self._uses_effects = action_features is not None
        self._actor_width = len(self._zero_actor[0])
        self._actor_weights = self._zero_actor
        self._critic_weights = self._zero_critic
        models = (model, *(model.with_batch(1) for _ in range(environments - 1)))
        self._environments = tuple(_Environment(network, self._zero_actor, self._zero_critic)
                                   for network in models)
        rates = dict(gamma=self._gamma, actor_decay=self._actor_decay, critic_decay=self._critic_decay,
                     actor_rate=self._actor_rate, critic_rate=self._critic_rate)
        hidden_rate = _learning_rate(hidden_learning_rate, "hidden_learning_rate")
        hidden_decay = self._gamma * _unit_interval(lambda_hidden, "lambda_hidden")
        self._native = NativeActor.built(actions, self._width, self._actor_width, self._uses_effects,
                                         record_layer % layer_count, self._timing, rates, hidden_rate, hidden_decay)
        if self._native is not None:
            for state in self._environments:
                state.heads = self._native.environment()
        if hidden_rate:
            self._teach_hidden_layer(model)

    def _teach_hidden_layer(self, model):
        """Give every environment the same hidden weights and its own traces for them."""
        layer = model._layers[0]
        if (self._native is None or not self._native.can_advance(model) or self._uses_effects
                or self._record_layer % len(model._layers) or layer.tau_m is not None or layer.tau_r is not None):
            raise ValueError("hidden_learning_rate requires the native CPU backend and a policy that reads the first "
                             "layer directly, without action_features or time constants of that layer's own")
        for state in self._environments:
            own = state.model._layers[0]
            own.weights, own.bias = layer.weights, layer.bias
            state.hidden = self._native.hidden_credit(layer)

    @property
    def actor_weights(self):
        """Actor weights. Direct policies have one row per action, ending in a bias.

        Policies using action_features have one shared row and no bias.
        """
        return self._actor_weights if self._native is None else self._native.actor_weights

    @property
    def critic_weights(self):
        """The critic's weights, with the bias in the final position."""
        return self._critic_weights if self._native is None else self._native.critic_weights

    def _environment(self, environment):
        environment = index(environment)
        if not 0 <= environment < len(self._environments):
            raise IndexError("environment is out of range")
        return self._environments[environment]

    def _advance(self, state, inputs):
        model = state.model
        if self._native is not None and self._native.can_advance(model):
            return self._native.advance(state, inputs, self._action_feature_layer)
        if model.device == "cpu":
            from . import _frozen_rates

            _frozen_rates(model, inputs, None, **self._timing)
            hidden = tuple(model._layers[self._record_layer].rates)
            effects = (None if self._action_feature_layer is None
                       else tuple(model._layers[self._action_feature_layer].rates))
        else:
            if self._block is None:
                from . import _frozen_rates

                rates = _frozen_rates(model, inputs, self._record_layer, **self._timing)
            else:
                rates = model.run_blocks(inputs, block=self._block, record_layer=self._record_layer, **self._timing)
            hidden = tuple(rates[-1, 0, feature] for feature in range(self._width))
            effects = None
        return (*hidden, 1.0), effects

    def _available(self, actions):
        if actions is None:
            return self._all_actions
        available = tuple(map(index, actions))
        if (not available or len(set(available)) != len(available)
                or min(available) < 0 or max(available) >= self._actions):
            raise ValueError("available_actions must contain distinct valid action indices")
        return available

    def _effects(self, features, available, effects):
        if len(available) == 1 or not self._uses_effects:
            return None
        if self._action_features is not None and effects is None:
            effects = tuple(tuple(row) for row in self._action_features(tuple(features[:-1]), available))
            if len(effects) != len(available) or any(
                len(row) != self._actor_width or not all(map(isfinite, row)) for row in effects
            ):
                raise ValueError("action_features must return one finite feature vector per available action")
        return effects

    def _evaluate_policy(self, features, available, effects=None):
        if len(available) == 1:
            return (1.0,), (1.0,), None
        if not self._uses_effects:
            logits = [_dot(self._actor_weights[action], features) for action in available]
        else:
            weights = self._actor_weights[0]
            effects = self._effects(features, available, effects)
            logits = [_dot(weights, row) for row in effects]
        highest = max(logits)
        masses = tuple(exp(logit - highest) for logit in logits)
        total = sum(masses)
        return tuple(mass / total for mass in masses), masses, effects

    def policy_probabilities(self, hidden, *, available_actions=None, effects=None):
        """Read action probabilities without stepping.

        Supply effects in available-action order when action_features names a layer.
        """
        features = tuple(hidden)
        if len(features) != self._width:
            raise ValueError(f"hidden expects {self._width} features")
        available = self._available(available_actions)
        if effects is not None:
            effects = tuple(tuple(row) for row in effects)
            if not self._uses_effects or len(effects) != len(available) or any(
                len(row) != self._actor_width or not all(map(isfinite, row)) for row in effects
            ):
                raise ValueError("effects must supply one finite feature vector per available action")
        elif self._action_feature_layer is not None and len(available) > 1:
            raise ValueError("effects is required to score action features from a layer without stepping")
        if self._native is not None:
            observation = (*features, 1.0)
            effects = self._effects(observation, available, effects)
            _, probabilities, _ = self._native.evaluate(observation, available, effects)
            return tuple(probabilities)
        probabilities, _, _ = self._evaluate_policy((*features, 1.0), available, effects)
        return self._full_policy(probabilities, available)

    def _full_policy(self, probabilities, available):
        full = [0.0] * self._actions
        for action, probability in zip(available, probabilities):
            full[action] = probability
        return tuple(full)

    def select_action(self, inputs=None, *, available_actions=None, environment=0):
        """Sample an action after advancing over the first observation or from cached next activity."""
        state = self._environment(environment)
        if state.pending is not None:
            raise RuntimeError("report the previous action's reward before selecting another action")
        available = self._available(available_actions)

        activity = state.next_activity
        if activity is None:
            if inputs is None:
                raise ValueError("inputs are required for the first action of an episode")
            activity = self._advance(state, inputs)
            state.next_activity = activity
        elif inputs is not None:
            raise ValueError("the next observation was already advanced; select_action() reuses its activity")

        features, flat_effects = activity
        effects = None
        if flat_effects is not None and len(available) > 1:
            width = self._actor_width
            effects = tuple(flat_effects[action * width:(action + 1) * width] for action in available)
        if self._native is not None:
            effects = self._effects(features, available, effects)
            draw = self._random.random() if len(available) > 1 else 0.0
            action, probabilities, gradient = self._native.evaluate(features, available, effects, draw, credit=True)
            decision = ActionDecision(action, tuple(probabilities))
            state.pending = (features, decision, gradient, probabilities)
            state.next_activity = None
            if state.hidden is not None:
                self._native.credit_choice(state)
            return decision
        probabilities, masses, effects = self._evaluate_policy(features, available, effects)
        chosen = 0 if len(available) == 1 else self._random.choices(range(len(available)), weights=masses)[0]
        decision = ActionDecision(available[chosen], self._full_policy(probabilities, available))
        if effects is None:
            effect_gradient = None
        else:
            # Store the policy derivative with the observation, even if the predictor changes before reward arrives.
            effect_gradient = tuple(value - _dot(probabilities, column)
                                    for value, column in zip(effects[chosen], zip(*effects)))
        state.pending = (features, decision, effect_gradient, None)
        state.next_activity = None
        return decision

    def decision_features(self, *, environment=0):
        """Return the pending decision's hidden activity for an additional readout."""
        pending = self._environment(environment).pending
        if pending is None:
            raise RuntimeError("select an action before reading its hidden activity")
        return tuple(pending[0][:-1])

    def report_reward(self, reward, next_inputs=None, *, terminated=False, truncated=False, environment=0):
        """Apply one TD update and return its error. Advance only when bootstrapping."""
        state = self._environment(environment)
        if state.pending is None:
            raise RuntimeError("select an action before reporting its reward")
        reward = float(reward)
        if not isfinite(reward):
            raise ValueError("reward must be finite")
        if not terminated and next_inputs is None:
            raise ValueError("next_inputs are required to bootstrap the transition")

        if self._native is not None:
            if self._native.can_advance(state.model):
                delta, next_activity = self._native.advance_reward(state, next_inputs, reward, terminated,
                                                                   truncated, self._action_feature_layer)
            else:
                next_activity = None if terminated else self._advance(state, next_inputs)
                delta = self._native.reward(state, reward, terminated, truncated, next_activity)
                if terminated or truncated:
                    state.model.reset_state()
                    next_activity = None
            state.pending = None
            state.next_activity = next_activity
            return delta

        features, decision, effect_gradient, _ = state.pending
        next_activity = None if terminated else self._advance(state, next_inputs)
        value = _dot(self._critic_weights, features)
        next_value = 0.0 if terminated else _dot(self._critic_weights, next_activity[0])
        delta = reward + self._gamma * next_value - value

        if not self._uses_effects:
            actor_trace = tuple(
                _trace(previous, (((action == decision.action) - probability) * feature for feature in features),
                       self._actor_decay)
                for action, (previous, probability) in enumerate(zip(state.actor_trace, decision.probabilities))
            )
        else:
            gradient = self._zero_actor[0] if effect_gradient is None else effect_gradient
            actor_trace = (_trace(state.actor_trace[0], gradient, self._actor_decay),)
        critic_trace = _trace(state.critic_trace, features, self._critic_decay)
        self._actor_weights = tuple(_step(weights, eligibility, self._actor_rate * delta)
                                    for weights, eligibility in zip(self._actor_weights, actor_trace))
        self._critic_weights = _step(self._critic_weights, critic_trace, self._critic_rate * delta)
        state.pending = None
        if terminated or truncated:
            state.actor_trace = self._zero_actor
            state.critic_trace = self._zero_critic
            state.model.reset_state()
        else:
            state.actor_trace = actor_trace
            state.critic_trace = critic_trace
            state.next_activity = next_activity
        return delta

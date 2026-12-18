"""TD(lambda) action and value heads for a latent-equilibrium network, and credit for the hidden layers they read."""

from __future__ import annotations

from array import array
from collections.abc import Mapping
from dataclasses import dataclass
from math import exp, isfinite
from operator import index
from random import Random
from typing import NamedTuple

from .._arguments import _step_parameters
from .._layers import _frozen_rates
from ._critics import Critic, CriticSet, elapsed_time, learning_rate, unit_interval
from ._native_actor import NativeActor, creditable, hidden_credit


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
    # How many discounted steps of time the last transition took.
    elapsed: float = 1.0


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
    then also teach the weights and biases of the hidden layers, shared by all
    environments, through which the actor made its choices. A positive
    hidden_update_limit is the longest step, as a Euclidean distance, that one
    reward may move them.

    critics adds critics by name, each a Critic with a discount, a weight in what
    teaches the policy, and a stream of rewards of its own.
    """

    def __init__(self, model, actions, *, dt, tau_m, tau_r, actor_learning_rate, critic_learning_rate,
                 gamma=0.99, lambda_actor=0.0, lambda_critic=0.0, record_layer=-2, block=None,
                 environments=1, seed=0, action_features=None, action_feature_width=None,
                 hidden_learning_rate=0.0, lambda_hidden=0.0, hidden_update_limit=0.0, critics=None):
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
        self._gamma = unit_interval(gamma, "gamma")
        self._actor_lambda = unit_interval(lambda_actor, "lambda_actor")
        self._critic_lambda = unit_interval(lambda_critic, "lambda_critic")
        self._actor_rate = learning_rate(actor_learning_rate, "actor_learning_rate")
        self._critic_rate = learning_rate(critic_learning_rate, "critic_learning_rate")
        self._critics = CriticSet(Critic(self._gamma, 1.0, "reward", self._critic_rate, self._critic_lambda), critics)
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
        hidden = dict(rate=learning_rate(hidden_learning_rate, "hidden_learning_rate"), gamma=self._gamma,
                      limit=learning_rate(hidden_update_limit, "hidden_update_limit"),
                      trace_decay=unit_interval(lambda_hidden, "lambda_hidden"))
        self._native = NativeActor.built(actions, self._width, self._actor_width, self._uses_effects,
                                         record_layer % layer_count, self._timing,
                                         dict(actor_rate=self._actor_rate, actor_lambda=self._actor_lambda),
                                         self._critics)
        if self._native is not None:
            for state in self._environments:
                state.heads = self._native.environment()
        elif not self._critics.is_single:
            raise RuntimeError("several critics need the CPU backend; build it with make")
        self._hidden_lambda = hidden["trace_decay"] if hidden["rate"] else 0.0
        if hidden["rate"]:
            self._teach_hidden_layers(model, hidden)

    def _teach_hidden_layers(self, model, settings):
        """Give every environment the same hidden weights and its own traces for them."""
        read = self._record_layer if self._action_feature_layer is None else self._action_feature_layer
        taught = model._layers[:read % len(model._layers) + 1]
        if (self._native is None or not self._native.can_advance(model) or self._action_features is not None
                or not creditable(taught)):
            raise ValueError("hidden_learning_rate requires the native CPU backend and a policy that reads the network "
                             "through layers without softmax or time constants of their own")
        for state in self._environments:
            for own, layer in zip(state.model._layers, taught):
                own.weights, own.bias = layer.weights, layer.bias
            state.hidden = hidden_credit(taught, 1, **settings)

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

    @property
    def critic_errors(self):
        """Each critic's TD error at the last reward, by name."""
        if self._native is None:
            raise RuntimeError("critic_errors needs the CPU backend; build it with make")
        return dict(zip(self._critics.names, self._native.errors))

    @property
    def critic_mix(self):
        """How much each critic's error counts in what teaches the policy, by name."""
        return self._critics.weights()

    def set_critic_mix(self, weights):
        """Change how much the named critics' errors count in what teaches the policy."""
        if self._native is None:
            raise RuntimeError("set_critic_mix needs the CPU backend; build it with make")
        self._critics.set_weights(weights)

    def critic_values(self, *, environment=0):
        """What each critic, by name, predicts from the pending decision's hidden activity."""
        features = (*self.decision_features(environment=environment), 1.0)
        return {name: _dot(self._native.critic(position), features)
                for position, name in enumerate(self._critics.names)}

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
            _frozen_rates(model, inputs, None, **self._timing)
            hidden = tuple(model._layers[self._record_layer].rates)
            effects = (None if self._action_feature_layer is None
                       else tuple(model._layers[self._action_feature_layer].rates))
        else:
            if self._block is None:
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

    @property
    def choices(self):
        """How many actions there are to choose from."""
        return self._actions

    @property
    def fading(self):
        """What a step leaves of the traces that fade the slowest."""
        return max(self._gamma * max(self._actor_lambda, self._hidden_lambda),
                   *(gamma * kept for gamma, kept in zip(self._critics.settings["gamma"],
                                                         self._critics.settings["critic_lambda"])))

    def watch(self, inputs, *, environment=0):
        """Let the network see an observation that calls for no action here."""
        state = self._environment(environment)
        if state.pending is not None or state.next_activity is not None:
            raise RuntimeError("only a resting learner watches")
        self._advance(state, inputs)

    def rest(self, *, environment=0):
        """Leave an episode to another learner for now. The next select_action() then takes the observation."""
        state = self._environment(environment)
        if state.pending is not None:
            raise RuntimeError("report the previous action's reward before resting")
        state.next_activity = None

    def keep_activity(self, share, *, environment=0):
        """Let only a share of the network's activity last, as when time has passed unseen; none at zero."""
        self._native_only("keep_activity").keep_activity(self._environment(environment),
                                                         unit_interval(share, "share"))

    def learn_from(self, errors, *, elapsed=1.0, ended=False, environment=0):
        """Let TD errors that another learner found teach the choices made here before.

        errors is the task's error, or errors by critic name. The traces of
        those choices first fade by elapsed steps; ended=True clears them
        and the network's activity afterwards, for the next episode.
        """
        native, state = self._native_only("learn_from"), self._environment(environment)
        values = array("d", bytes(8 * len(self._critics)))
        for name, error in (errors.items() if isinstance(errors, Mapping) else ((CriticSet.OWN, errors),)):
            values[self._critics.position(name)] = error
        if not all(map(isfinite, values)):
            raise ValueError("errors must be finite")
        native.learn_from(state, values, elapsed_time(elapsed), bool(ended))
        if ended:
            state.model.reset_state()
            state.next_activity = None

    @property
    def errors(self):
        """The latest TD error of each critic, by name."""
        return dict(zip(self._critics.names, self._native_only("errors").errors))

    def _native_only(self, name):
        if self._native is None:
            raise RuntimeError(f"{name} needs the CPU backend; build it with make")
        return self._native

    def decision_features(self, *, environment=0):
        """Return the pending decision's hidden activity for an additional readout."""
        pending = self._environment(environment).pending
        if pending is None:
            raise RuntimeError("select an action before reading its hidden activity")
        return tuple(pending[0][:-1])

    def report_reward(self, reward, next_inputs=None, *, terminated=False, truncated=False, environment=0,
                      streams=None, elapsed=1.0):
        """Apply one TD update and return the error that taught the policy. Advance only when bootstrapping.

        streams gives the other critics' rewards by stream name. elapsed is how
        much time the transition took, counted in the steps gamma discounts.
        """
        state = self._environment(environment)
        if state.pending is None:
            raise RuntimeError("select an action before reporting its reward")
        rewards = self._critics.rewards(reward, streams)
        elapsed = elapsed_time(elapsed)
        if not terminated and next_inputs is None:
            raise ValueError("next_inputs are required to bootstrap the transition")

        if self._native is not None:
            state.elapsed = elapsed
            if self._native.can_advance(state.model):
                delta, next_activity = self._native.advance_reward(state, next_inputs, rewards, terminated,
                                                                   truncated, self._action_feature_layer)
            else:
                next_activity = None if terminated else self._advance(state, next_inputs)
                delta = self._native.reward(state, rewards, terminated, truncated, next_activity)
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
        gamma = self._gamma if elapsed == 1.0 else self._gamma ** elapsed
        actor_decay, critic_decay = gamma * self._actor_lambda, gamma * self._critic_lambda
        delta = rewards[0] + gamma * next_value - value

        if not self._uses_effects:
            actor_trace = tuple(
                _trace(previous, (((action == decision.action) - probability) * feature for feature in features),
                       actor_decay)
                for action, (previous, probability) in enumerate(zip(state.actor_trace, decision.probabilities))
            )
        else:
            gradient = self._zero_actor[0] if effect_gradient is None else effect_gradient
            actor_trace = (_trace(state.actor_trace[0], gradient, actor_decay),)
        critic_trace = _trace(state.critic_trace, features, critic_decay)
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

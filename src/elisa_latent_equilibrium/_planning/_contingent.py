"""Finite-horizon planning with explicit uncertain successor observations."""

from __future__ import annotations

from itertools import islice
from math import fsum, isfinite
from operator import index
from threading import Lock
from typing import NamedTuple

from ._rollout import _RolloutBatch


class ObservationOutcome(NamedTuple):
    """A possible visible successor, its likelihood and immediate utility."""

    observation: tuple[float, ...]
    probability: float
    reward: float = 0.0
    terminal: bool = False


class ObservationBranch(NamedTuple):
    """A continuation conditioned on one visible outcome."""

    observation: tuple[float, ...]
    probability: float
    posterior: tuple[float, ...]
    terminal: bool
    decision: ContingentDecision | None


class ContingentDecision(NamedTuple):
    """One action with a separate continuation for each possible observation."""

    action: int
    expected_reward: float
    branches: tuple[ObservationBranch, ...]

    def after(self, observation, *, terminal=False):
        """Find the branch for an actual observation, or return None for an unmodeled outcome."""
        observed = tuple(observation)
        return next((branch for branch in self.branches
                     if branch.observation == observed and branch.terminal == terminal), None)


class ContingentPlan(NamedTuple):
    """A decision tree and the work spent building it."""

    decision: ContingentDecision
    completed_depth: int
    evaluations: int
    imagined_steps: int
    distinct_forecasts: int


class _Hypothesis(NamedTuple):
    state: tuple
    rates: tuple
    identity: tuple


class _BudgetReached(Exception):
    """The next complete set of hypothesis predictions would exceed the budget."""


class _Work:
    def __init__(self, cap):
        self.cap = cap
        self.evaluations = self.imagined = 0
        self.forecasts = {}
        self.groups = {}
        self.transitions = {}
        self.decisions = {}
        self.menus = {}

    def spend(self, forecasts):
        if self.evaluations + forecasts > self.cap:
            raise _BudgetReached
        self.evaluations += forecasts


class ContingentSuccessorPlanner:
    """Plan over alternative EVLE states and their action-conditioned observations.

    Each batch-one CPU predictor represents a hypothesis and has already seen
    the current observation. An outcome decoder supplies the probabilities of
    possible visible observations given one hypothesis and action. Search
    weights rewards by those probabilities and can choose a different
    continuation after each visible result. It never advances a live predictor.
    """

    def __init__(self, predictors, *, max_outcomes=4, to_observation=None):
        self._predictors = tuple(predictors)
        limit = index(max_outcomes)
        if not self._predictors or limit < 1:
            raise ValueError("supply at least one predictor and a positive max_outcomes")
        models = tuple(predictor.network for predictor in self._predictors)
        if len({id(model) for model in models}) != len(models):
            raise ValueError("each hypothesis needs its own live predictor state")
        if any(model.device != "cpu" or model._layers[0].batch != 1 for model in models):
            raise ValueError("each hypothesis needs a batch-one CPU predictor")
        self._actions = self._predictors[0]._actions
        if any(predictor._actions != self._actions for predictor in self._predictors):
            raise ValueError("predictors must share the same action menu")
        if to_observation is not None and not callable(to_observation):
            raise TypeError("to_observation must be callable")
        self._limit = limit
        self._observation = to_observation
        self._rollouts = tuple(_RolloutBatch(model, limit, predictor._timing)
                               for model, predictor in zip(models, self._predictors))
        self._lock = Lock()

    def plan(self, observation, probabilities, actions, outcomes, *, horizon, max_evaluations, discount=1.0):
        """Build the best policy at the deepest fully evaluated horizon.

        actions is a collection of action IDs or a function of the visible
        observation. outcomes receives (hypothesis_index, action, forecast)
        and returns up to max_outcomes ObservationOutcome values. Each
        distribution must sum to one. Hypotheses with zero prior are skipped.
        Callbacks must return consistent results for identical inputs within
        a plan. Encode any visible reward evidence into the observation key.
        """
        depth, budget = index(horizon), index(max_evaluations)
        discount = float(discount)
        if min(depth, budget) < 1 or not 0.0 <= discount <= 1.0:
            raise ValueError("horizon and max_evaluations must be positive and discount must be in [0, 1]")
        prior = tuple(float(weight) for weight in probabilities)
        if (len(prior) != len(self._predictors) or not all(isfinite(weight) and weight >= 0 for weight in prior)
                or not any(prior)):
            raise ValueError("probabilities must provide a nonnegative prior over all hypotheses")
        scale = max(prior)
        scaled = tuple(weight / scale for weight in prior)
        mass = fsum(scaled)
        prior = tuple(weight / mass for weight in scaled)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("this planner already has an active search")
        try:
            hypotheses = tuple(_hypothesis(*rollout.start()) if weight else None
                               for rollout, weight in zip(self._rollouts, prior))
            menu = actions if callable(actions) else self._menu(actions)
            work = _Work(budget)
            result = None
            observed = _finite_vector(observation)
            for level in range(1, depth + 1):
                try:
                    decision = self._decision(observed, hypotheses, prior, menu, outcomes, level, discount, work)
                except _BudgetReached:
                    break
                if decision is None:
                    break
                result = (decision, level)
            return None if result is None else ContingentPlan(*result, work.evaluations, work.imagined, len(work.forecasts))
        finally:
            self._lock.release()

    def _decision(self, observation, hypotheses, prior, menu, outcomes, depth, discount, work):
        identities = tuple(hypothesis.identity if weight else None for hypothesis, weight in zip(hypotheses, prior))
        key = observation, identities, prior, depth
        if key in work.decisions:
            return work.decisions[key]
        actions = self._available(observation, menu, work)
        best = None
        active = sum(weight > 0 for weight in prior)
        for action in actions:
            work.spend(active)
            group_key = identities, prior, action
            if group_key not in work.groups:
                distributions = self._predict(hypotheses, prior, action, outcomes, work)
                work.groups[group_key] = _group_outcomes(distributions, prior)
            groups = work.groups[group_key]
            continuations = self._continue(hypotheses, groups, menu, work) if depth > 1 and discount else {}
            branches, contributions = [], []
            for (observed, terminal), (weights, reward) in groups.items():
                mass = fsum(weights)
                posterior = tuple(weight / mass for weight in weights)
                child = None
                if not terminal and observed in continuations:
                    child = self._decision(observed, continuations[observed], posterior, menu, outcomes,
                                           depth - 1, discount, work)
                branches.append(ObservationBranch(observed, mass, posterior, terminal, child))
                contributions.append(reward + (mass * discount * child.expected_reward if child else 0.0))
            expected = fsum(contributions)
            if best is None or expected > best.expected_reward:
                best = ContingentDecision(action, expected, tuple(branches))
        work.decisions[key] = best
        return best

    def _predict(self, hypotheses, prior, action, outcomes, work):
        for slot, (predictor, hypothesis, weight) in enumerate(zip(self._predictors, hypotheses, prior)):
            if not weight:
                yield ()
                continue
            key = slot, hypothesis.rates, action
            if key in work.forecasts:
                yield work.forecasts[key]
                continue
            forecast, = predictor._effects_from_rates(hypothesis.rates, (action,))
            if not all(map(isfinite, forecast)):
                raise FloatingPointError("predictor produced nonfinite features during planning")
            distribution = tuple(islice(outcomes(slot, action, forecast), self._limit + 1))
            if not 1 <= len(distribution) <= self._limit:
                raise ValueError("the outcome decoder exceeded max_outcomes or supplied no outcome")
            checked = tuple(_checked_outcome(item) for item in distribution)
            mass = fsum(outcome.probability for outcome in checked)
            if abs(mass - 1.0) > 1e-6:
                raise ValueError("outcome probabilities must sum to one for each hypothesis")
            work.forecasts[key] = tuple(outcome._replace(probability=outcome.probability / mass) for outcome in checked)
            yield work.forecasts[key]

    def _continue(self, hypotheses, groups, menu, work):
        count = len(hypotheses)
        states = {observation: [None] * count for observation, done in groups
                  if not done and self._available(observation, menu, work)}
        for slot, (rollout, hypothesis) in enumerate(zip(self._rollouts, hypotheses)):
            visible = [observation for observation in states if groups[observation, False][0][slot] > 0.0]
            if not visible:
                continue
            requested = [(observation, observation if self._observation is None
                          else _finite_vector(self._observation(slot, observation))) for observation in visible]
            missing = {inputs: None for _, inputs in requested
                       if (slot, hypothesis.identity, inputs) not in work.transitions}
            if missing:
                speculative = rollout.advance(tuple(missing), [hypothesis.state] * len(missing))
                work.imagined += len(speculative)
                for inputs, (state, rates) in zip(missing, speculative):
                    work.transitions[slot, hypothesis.identity, inputs] = _hypothesis(state, rates)
            for observed, inputs in requested:
                states[observed][slot] = work.transitions[slot, hypothesis.identity, inputs]
        return states

    def _available(self, observation, menu, work):
        if not callable(menu):
            return menu
        if observation not in work.menus:
            work.menus[observation] = self._menu(menu(observation))
        return work.menus[observation]

    def _menu(self, actions):
        options = tuple(map(index, islice(actions, self._actions + 1)))
        if len(set(options)) != len(options) or any(not 0 <= value < self._actions for value in options):
            raise ValueError("each action menu must contain distinct valid action indices")
        return options


def _hypothesis(state, rates):
    # A queued row must outlive the scratch arena that produced it.
    packed = tuple(layer.tobytes() for layer in state)
    immutable = tuple(memoryview(row).cast("f") for row in packed)
    return _Hypothesis(immutable, rates, (packed, rates))


def _finite_vector(observation):
    values = tuple(observation)
    if not all(map(isfinite, values)):
        raise ValueError("observations must contain finite values")
    return values


def _checked_outcome(outcome):
    observed = _finite_vector(outcome.observation)
    probability, reward = float(outcome.probability), float(outcome.reward)
    if not 0.0 <= probability <= 1.0 or not isfinite(reward):
        raise ValueError("outcomes require finite rewards and probabilities in [0, 1]")
    return ObservationOutcome(observed, probability, reward, bool(outcome.terminal))


def _group_outcomes(distributions, prior):
    weights, rewards = {}, {}
    for slot, (distribution, belief) in enumerate(zip(distributions, prior)):
        for item in distribution:
            mass = belief * item.probability
            if not mass:
                continue
            key = item.observation, item.terminal
            weights.setdefault(key, [0.0] * len(prior))[slot] += mass
            rewards.setdefault(key, []).append(mass * item.reward)
    return {key: (hypotheses, fsum(rewards[key])) for key, hypotheses in weights.items()}

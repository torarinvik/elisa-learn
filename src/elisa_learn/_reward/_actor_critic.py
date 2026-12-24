"""An actor and critics that read a network's rates and choose for one environment at a time."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable, Mapping
from ctypes import c_void_p
from math import isfinite
from operator import attrgetter, index
from random import Random
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from .._arguments import _step_parameters, _thread_count
from .._callers import Closed, refuse_own
from .._handles import RUNNING, Handle, done, still_running
from .._layers import _cpu_backend, _frozen_rates, _sequence_buffer
from .._library_binding import explained
from .._library_calls import _NOTHING as _LENT_NOTHING, choice, lend, measuring, quick, real, sizing, whole
from .._network import MultilayerGLE
from .._owned import at_home
from ._critics import Critic, CriticSet, elapsed_time, learning_rate, unit_interval
from ._environment import turns_taken
from ._refusals import DIVERGED, EARLY, UNSTARTED, refusal

if TYPE_CHECKING:
    from typing import SupportsIndex

    from typing_extensions import TypeGuard

    from .._layers import DenseGLE
    from .._types import Dynamics, FilePath, NetworkFrames
    from ._environment import NativeEnvironment

    Scored = Callable[[tuple[float, ...], tuple[int, ...]], Iterable[Iterable[float]]]

_NOTHING: Final = array("d")
# How many layers rewards teach, and how far each environment has got, beside its latest action, as `actor_layout.elisa` says.
_TAUGHT, _STAGES = 7, 10
_IDLE, _PENDING = 0, 2
_OPEN, _ENDED, _BROKEN_OFF = 0, 1, 2
# Those of the actor's parts that are read or written here.
_SETTINGS, _WEIGHTS, _ERRORS, _RANDOM, _ACTOR, _CRITIC, _FEATURES, _PROBABILITIES = 0, 4, 5, 6, 7, 8, 11, 13
_CANCELLED, _SETTING = 5, 11
_OWNED: Final = attrgetter("_owned")


class ActionDecision(NamedTuple):
    """The sampled action and its policy's probabilities in action-index order."""

    action: int
    probabilities: tuple[float, ...]


def _lends_layers(model: object) -> TypeGuard[MultilayerGLE]:
    """Whether the library may run the network itself, instead of a method that it has of its own or on a GPU."""
    return (type(model) is MultilayerGLE and model.device == "cpu"
            and "run" not in vars(model) and "reset_state" not in vars(model))


class ActorCritic(Closed):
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

    What the actor has learned, seen and drawn belongs to the library, and Elisa
    does everything with it. A copy or a pickled agent carries on. save() writes
    it to a file without the model, which is saved by itself. Python runs the network itself where it is on a GPU or has a run() of its own,
    and calls action_features where that is a function.
    """

    def __init__(self, model: MultilayerGLE, actions: SupportsIndex, *, dt: float, tau_m: float, tau_r: float,
                 actor_learning_rate: float, critic_learning_rate: float, gamma: float = 0.99, lambda_actor: float = 0.0,
                 lambda_critic: float = 0.0, record_layer: SupportsIndex = -2, block: SupportsIndex | None = None,
                 environments: SupportsIndex = 1, seed: int = 0, action_features: Scored | SupportsIndex | None = None,
                 action_feature_width: SupportsIndex | None = None, hidden_learning_rate: float = 0.0,
                 lambda_hidden: float = 0.0, hidden_update_limit: float = 0.0,
                 critics: Mapping[str, Critic] | None = None) -> None:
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
        self._timing: Dynamics = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}
        self._block, self._threads = block, _thread_count(None)
        self._record_layer = record_layer % layer_count
        self._width, self._actions = model._layers[record_layer].outputs, actions
        self._menu = array("I", range(actions))
        gamma = unit_interval(gamma, "gamma")
        actor_decay = unit_interval(lambda_actor, "lambda_actor")
        critic_decay = unit_interval(lambda_critic, "lambda_critic")
        actor_rate = learning_rate(actor_learning_rate, "actor_learning_rate")
        critic_rate = learning_rate(critic_learning_rate, "critic_learning_rate")
        self._critics = CriticSet(Critic(gamma, 1.0, "reward", critic_rate, critic_decay), critics)
        self._effect_layer, self._action_features, self._shown = self._scoring(model, action_features, action_feature_width)
        hidden_rate = learning_rate(hidden_learning_rate, "hidden_learning_rate")
        limit = learning_rate(hidden_update_limit, "hidden_update_limit")
        hidden_decay = unit_interval(lambda_hidden, "lambda_hidden")
        taught: tuple[DenseGLE, ...] = ()
        if hidden_rate:
            read = self._record_layer if self._effect_layer is None else self._effect_layer
            taught = model._layers[:read + 1]
        self._begin(environments, taught, array("d", (dt, tau_m, tau_r, actor_rate, actor_decay, hidden_rate, hidden_decay,
                                                      limit)), Random(seed))
        self._attend(model, environments)
        if taught and (not _lends_layers(model) or self._action_features is not None
                       or not self._teachable()):
            raise ValueError("hidden_learning_rate requires the native CPU backend and a policy that reads the network "
                             "through layers without softmax or time constants of their own")

    def _attend(self, model: MultilayerGLE, environments: int) -> None:
        """Give each environment after the first a copy of the network at rest."""
        self._models = (model, *(model.with_batch(1) for _ in range(environments - 1)))
        self._share_taught()

    def _share_taught(self) -> None:
        """Let the layers that rewards teach have one set of weights, the first environment's, wherever that lies now."""
        first = self._models[0]._layers[:self._counts[_TAUGHT]]
        for other in self._models[1:]:
            for own, layer in zip(other._layers, first):
                if own.weights is not layer.weights:
                    own._install_packed_views({"weights": layer.weights, "bias": layer.bias})

    def _scoring(self, model: MultilayerGLE, features: Scored | SupportsIndex | None,
                 width: SupportsIndex | None) -> tuple[int | None, Scored | None, int]:
        """The layer or the function that shows features of each action, if any does, and how many."""
        if features is None:
            if width is not None:
                raise ValueError("action_feature_width requires action_features")
            return None, None, 0
        if callable(features):
            if width is None or index(width) < 1:
                raise ValueError("a callable action_features requires positive action_feature_width")
            return None, features, index(width)
        layer, count = index(features), len(model._layers)
        if model.device != "cpu" or not -count <= layer < count:
            raise ValueError("an action feature layer must select a layer of a CPU network")
        shown, remainder = divmod(model._layers[layer].outputs, self._actions)
        if shown < 1 or remainder or (width is not None and index(width) != shown):
            raise ValueError("the action feature layer must emit one equal-width vector per action")
        return layer % count, None, shown

    def _begin(self, environments: int, taught: tuple[DenseGLE, ...], settings: array[float], source: Random) -> None:
        backend = _cpu_backend()
        counts = array("Q", bytes(8 * sizing("actor_counts")(whole(environments))))
        cells, values = array("Q", (0,)), array("Q", (0,))
        shape = array("Q", (environments, self._width, self._actions, self._shown, len(self._critics), self._record_layer,
                            0 if self._effect_layer is None else self._effect_layer + 1, len(taught),
                            sum(layer.inputs + 1 for layer in taught),
                            sum((layer.inputs + 1) * layer.outputs for layer in taught)))
        if backend.actor_describe(counts, shape) or quick("actor_sizes")(*lend(counts), *lend(cells), *lend(values)):
            raise ValueError("an actor cannot have these dimensions")
        actor = counts, array("f", bytes(4 * cells[0])), array("d", bytes(8 * values[0]))
        if backend.actor_begin(*actor, settings, self._critics.settings, 0):
            raise ValueError("an actor cannot have these settings")
        self._hold(self._owned(actor))
        words = array("d", source.getstate()[1])
        self._part(_RANDOM)[:len(words)] = words

    @staticmethod
    def _owned(actor: tuple[array[int], array[float], array[float]]) -> Handle:
        """An actor of the library's that goes on where these arrays are."""
        return Handle("agent", *lend(actor[0]), *lend(actor[1]), *lend(actor[2]))

    def _hold(self, agent: Handle) -> None:
        """Keep the library's actor, and live views of what every step reads."""
        counts, cells, values = agent.lent("Qfd")
        self._agent, self._counts, self._actor = agent, counts, (counts, cells, values)
        # The same as the library's functions for an actor's arrays take them.
        self._lent_actor: tuple[Any, ...] = (*lend(counts), *lend(cells), *lend(values))
        self._features, self._probabilities = self._part(_FEATURES), self._part(_PROBABILITIES)
        self._chosen, self._delta = array("I", (0,)), array("d", (0.0,))
        self._lent_menu, self._lent_chosen, self._lent_delta = map(lend, (self._menu, self._chosen, self._delta))
        # What _here() last answered for each environment, and for which numbers.
        self._known: dict[int, tuple[tuple[int, int, int], tuple[Any, ...]]] = {}

    def _part(self, number: int) -> memoryview[float]:
        """The live values of one of the actor's parts, as the library numbers them."""
        found = array("Q", (0, 0))
        if quick("actor_place")(*lend(self._counts), whole(number), *lend(found)):
            raise ValueError("there is no such part")
        return self._actor[2][found[0]:found[0] + found[1]]

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        for view in ("_agent", "_lent_actor", "_features", "_probabilities", "_counts", "_chosen", "_delta", "_lent_menu",
                     "_lent_chosen", "_lent_delta", "_known"):
            del state[view]
        counts, cells, values = self._actor
        return {**state, "_actor": (array("Q", counts.tobytes()), array("f", cells.tobytes()), array("d", values.tobytes()))}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._hold(self._owned(state["_actor"]))
        self._share_taught()

    def save(self, path: FilePath) -> None:
        """Keep what the actor has learned, seen and drawn in a file, for load(), also between an action and its reward.

        The model is saved by itself. An episode under way in another
        environment than the first loses its network's activity, which
        only a copied or pickled agent keeps.
        """
        self._agent.save(path)

    def load(self, path: FilePath) -> None:
        """Go on as save() wrote it of an actor with as many environments, actions and critics that read layers of the same widths.

        The rates, decays and time constants come from it too. The critics keep the names and streams they have here.
        """
        agent = Handle.load("agent", path)
        if agent.lent("Qfd")[0][:_STAGES] != self._counts[:_STAGES]:
            raise ValueError("the file is of an actor of another shape")
        self._hold(agent)
        dt, tau_m, tau_r = self._part(_SETTINGS)[:3]
        self._timing = {"dt": dt, "tau_m": tau_m, "tau_r": tau_r}
        self._attend(self._models[0], len(self._models))

    def _lent(self, environment: int) -> tuple[int, int, int] | None:
        """The library's numbers for the actor, the first network and this environment's, or None where it cannot run them all."""
        if type(self) is not ActorCritic or self._action_features is not None or not (
                _lends_layers(self._models[0]) and _lends_layers(self._models[environment])):
            return None
        return self._numbers(environment)

    def _numbers(self, environment: int) -> tuple[int, int, int]:
        """The same for networks known to lend their layers, which are at home then and have told their scales."""
        model, shared = self._models[environment], at_home(self._models[0])
        shared.lent()
        if not environment:
            return self._agent.key, shared._room.number, shared._room.number
        own = model._owned
        # A network that shows the first one's weights in some layers still has a place for its own.
        if own is None or not self._counts[_TAUGHT]:
            own = at_home(model)
        if self._counts[_TAUGHT]:
            self._share_taught()
        own.lent()
        return self._agent.key, shared._room.number, own._room.number

    def _teachable(self) -> bool:
        """Whether rewards can teach the first network's layers as the actor says that they should."""
        status = quick("agent_fits")(*self._here(0)[:2])
        if status == RUNNING:
            done(status, self._numbers(0)[1])
        if status == _SETTING:
            self._models[0]._cpu_bindings(self._timing["dt"], recheck=True)
        return not status

    def _here(self, environment: int) -> tuple[Any, ...]:
        """The numbers and the environment, as the library's functions for an actor in one of them take them."""
        numbers, known = self._numbers(environment), self._known.get(environment)
        if known is None or known[0] != numbers:
            known = self._known[environment] = numbers, tuple(map(whole, (*numbers, environment)))
        return known[1]

    def _ran_elsewhere(self, environment: int) -> None:
        """Note that a call of the library's has run this environment's network and counted its steps."""
        self._models[environment]._block_learner.continues = False

    def _decided(self, environment: int) -> ActionDecision:
        """The environment's latest action, with the probabilities it was drawn by."""
        first = environment * self._actions
        return ActionDecision(self._counts[_STAGES + 2 * environment + 1],
                              tuple(self._probabilities[first:first + self._actions]))

    @property
    def actor_weights(self) -> tuple[tuple[float, ...], ...]:
        """Actor weights. Direct policies have one row per action, ending in a bias.

        Policies using action_features have one shared row and no bias.
        """
        weights = self._part(_ACTOR)
        width = self._shown or self._width + 1
        return tuple(tuple(weights[start:start + width]) for start in range(0, len(weights), width))

    @property
    def critic_weights(self) -> tuple[float, ...]:
        """The critic's weights, with the bias in the final position."""
        return tuple(self._part(_CRITIC)[:self._width + 1])

    @property
    def critic_errors(self) -> dict[str, float]:
        """Each critic's TD error at the last reward, by name."""
        return dict(zip(self._critics.names, self._part(_ERRORS)))

    @property
    def errors(self) -> dict[str, float]:
        """The latest TD error of each critic, by name."""
        return self.critic_errors

    @property
    def critic_mix(self) -> dict[str, float]:
        """How much each critic's error counts in what teaches the policy, by name."""
        return dict(zip(self._critics.names, self._part(_WEIGHTS)))

    def set_critic_mix(self, weights: Mapping[str, float]) -> None:
        """Change how much the named critics' errors count in what teaches the policy."""
        changed = self._critics.reweighed(self._part(_WEIGHTS), weights)
        done(quick("actor_reweigh")(*self._lent_actor, *lend(changed)))

    def critic_values(self, *, environment: SupportsIndex = 0) -> dict[str, float]:
        """What each critic, by name, predicts from the pending decision's hidden activity."""
        refuse_own(self, ActorCritic, ("decision_features",), "override critic_values() too")
        environment = self._pending(environment)
        values = array("d", bytes(8 * len(self._critics)))
        self._checked(quick("actor_predict")(*self._lent_actor, whole(environment), *lend(values)))
        return dict(zip(self._critics.names, values))

    @property
    def choices(self) -> int:
        """How many actions there are to choose from."""
        return self._actions

    @property
    def fading(self) -> float:
        """What a step leaves of the traces that fade the slowest."""
        return measuring("agent_fading")(self._agent.number)

    def _place(self, environment: SupportsIndex) -> int:
        environment = index(environment)
        if not 0 <= environment < len(self._models):
            raise IndexError("environment is out of range")
        if environment and self._counts[_TAUGHT]:
            self._share_taught()
        return environment

    def _stage(self, environment: int) -> int:
        return self._counts[_STAGES + 2 * environment]

    def _pending(self, environment: SupportsIndex) -> int:
        environment = self._place(environment)
        if self._stage(environment) != _PENDING:
            raise RuntimeError("select an action before reading its hidden activity")
        return environment

    def _checked(self, status: int, call: str = "") -> None:
        if status == RUNNING:
            done(status, self._agent.key)
        if status:
            raise refusal(status, call)

    def _out_of_turn(self, status: int, call: str) -> Exception:
        """What to raise where the stage does not allow a call: a call that is still running is the reason, if there is one."""
        return still_running(self._agent.key) or refusal(status, call)

    def _went(self, status: int, environment: int, call: str = "") -> None:
        """Go on after a call that ran this environment's network, or say why it could not."""
        model = self._models[environment]
        # A policy that diverged did so after the network ran.
        if status in (0, DIVERGED):
            model._block_learner.continues = False
        if status == _SETTING:
            model._refused(self._timing["dt"])
        self._checked(status, call)

    def _available(self, actions: Iterable[SupportsIndex] | None) -> array[int]:
        if actions is None:
            return self._menu
        available = tuple(map(index, actions))
        if (not available or len(set(available)) != len(available)
                or min(available) < 0 or max(available) >= self._actions):
            raise ValueError("available_actions must contain distinct valid action indices")
        return array("I", available)

    def _scored(self, features: tuple[float, ...], available: array[int]) -> array[float]:
        """What the function given as action_features says of the actions, one row after another."""
        if self._action_features is None or len(available) == 1:
            return _NOTHING
        return self._rows(self._action_features(features, tuple(available)), len(available),
                          "action_features must return one finite feature vector per available action")

    def _rows(self, rows: Iterable[Iterable[float]], count: int, refusal: str) -> array[float]:
        """Rows of features for `count` actions as one buffer."""
        packed = [array("d", row) for row in rows]
        if len(packed) != count or any(len(row) != self._shown or not all(map(isfinite, row)) for row in packed):
            raise ValueError(refusal)
        return array("d", b"".join(packed))

    def policy_probabilities(self, hidden: Iterable[float], *, available_actions: Iterable[SupportsIndex] | None = None,
                             effects: Iterable[Iterable[float]] | None = None) -> tuple[float, ...]:
        """Read action probabilities without stepping.

        Supply effects in available-action order when action_features names a layer.
        """
        features = array("d", hidden)
        if len(features) != self._width:
            raise ValueError(f"hidden expects {self._width} features")
        available = self._available(available_actions)
        if effects is not None:
            refusal = "effects must supply one finite feature vector per available action"
            if not self._shown:
                raise ValueError(refusal)
            shown = self._rows(effects, len(available), refusal)
        elif self._effect_layer is not None and len(available) > 1:
            raise ValueError("effects is required to score action features from a layer without stepping")
        else:
            shown = self._scored(tuple(features), available)
        probabilities = array("d", bytes(8 * self._actions))
        self._checked(quick("actor_weigh")(*self._lent_actor, *lend(features), *lend(available), *lend(shown), *lend(probabilities)))
        return tuple(probabilities)

    def _frames(self, model: MultilayerGLE, inputs: NetworkFrames | None) -> tuple[Any, ...]:
        """The observations as the library's functions take them, or none."""
        if inputs is None:
            return _LENT_NOTHING
        frames = _sequence_buffer(inputs, 1, model._layers[0].inputs, "inputs")
        if not len(frames):
            raise ValueError("inputs must contain at least one frame")
        return lend(frames)

    def _run(self, model: MultilayerGLE, inputs: NetworkFrames) -> tuple[array[float], array[float]]:
        """Run a network that the library cannot, and return the rates it reads and what a layer shows of the actions."""
        if model.device == "cpu":
            _frozen_rates(model, inputs, None, **self._timing)
            effects = _NOTHING if self._effect_layer is None else array("d", model._layers[self._effect_layer].rates)
            return array("d", model._layers[self._record_layer].rates), effects
        if self._block is None:
            rates = _frozen_rates(model, inputs, self._record_layer, **self._timing)
        else:
            rates = model.run_blocks(inputs, block=self._block, record_layer=self._record_layer, **self._timing)
        return array("d", memoryview(rates).cast("B").cast("f")[-self._width:]), _NOTHING

    def _shown_by(self, model: MultilayerGLE, inputs: NetworkFrames) -> tuple[Any, ...]:
        """What _run() finds, as the library's functions take it."""
        rates, effects = self._run(model, inputs)
        return *lend(rates), *lend(effects)

    def _observe(self, environment: int, inputs: NetworkFrames) -> None:
        """Show an environment the first observation of an episode."""
        model = self._models[environment]
        if _lends_layers(model):
            self._went(quick("agent_observe")(*self._here(environment), choice(self._threads),
                                              *self._frames(model, inputs)), environment)
        else:
            self._checked(quick("actor_show")(*self._lent_actor, whole(environment), *self._shown_by(model, inputs)))

    def select_action(self, inputs: NetworkFrames | None = None, *,
                      available_actions: Iterable[SupportsIndex] | None = None,
                      environment: SupportsIndex = 0) -> ActionDecision:
        """Sample an action after advancing over the first observation or from cached next activity."""
        environment = self._place(environment)
        stage = self._stage(environment)
        if stage == _PENDING:
            raise self._out_of_turn(EARLY, "choose")
        available = self._available(available_actions)
        if stage == _IDLE:
            if inputs is None:
                raise self._out_of_turn(UNSTARTED, "choose")
        elif inputs is not None:
            raise ValueError("the next observation was already advanced; select_action() reuses its activity")
        model = self._models[environment]
        # A policy over frozen layers chooses by what was seen before, and needs no network for that.
        runs = inputs is not None or self._counts[_TAUGHT]
        if runs and self._action_features is None and _lends_layers(model):
            menu = self._lent_menu if available_actions is None else lend(available)
            self._went(quick("agent_choose")(*self._here(environment), choice(self._threads), *self._frames(model, inputs),
                                             *menu, *_LENT_NOTHING, *self._lent_chosen), environment)
        else:
            if inputs is not None:
                self._observe(environment, inputs)
            shown = _NOTHING
            if self._action_features is not None:
                shown = self._scored(self._seen(environment), available)
            # Without a network or an observation, the choice goes by what was shown before.
            self._checked(quick("actor_choose")(*_LENT_NOTHING, *_LENT_NOTHING, *self._lent_actor, whole(environment), *_LENT_NOTHING,
                                                *lend(available), *lend(shown), choice(0), *self._lent_chosen))
        return self._decided(environment)

    def watch(self, inputs: NetworkFrames, *, environment: SupportsIndex = 0) -> None:
        """Let the network see an observation that calls for no action here."""
        environment = self._place(environment)
        if self._stage(environment) != _IDLE:
            raise self._out_of_turn(EARLY, "watch")
        self._observe(environment, inputs)
        self._checked(quick("actor_rest")(*self._lent_actor, whole(environment)))

    def rest(self, *, environment: SupportsIndex = 0) -> None:
        """Leave an episode to another learner for now. The next select_action() then takes the observation."""
        environment = self._place(environment)
        if self._stage(environment) == _PENDING:
            raise self._out_of_turn(EARLY, "rest")
        self._checked(quick("actor_rest")(*self._lent_actor, whole(environment)))

    def keep_activity(self, share: float, *, environment: SupportsIndex = 0) -> None:
        """Let only a share of the network's activity last, as when time has passed unseen; none at zero."""
        environment = self._place(environment)
        model, share = self._models[environment], unit_interval(share, "share")
        if model.device != "cpu":
            raise ValueError("keep_activity() takes a CPU network")
        self._checked(quick("agent_fade")(*self._here(environment), real(share)))

    def learn_from(self, errors: float | Mapping[str, float], *, elapsed: float = 1.0, ended: bool = False,
                   environment: SupportsIndex = 0) -> None:
        """Let TD errors that another learner found teach the choices made here before.

        errors is the task's error, or errors by critic name. The traces of
        those choices first fade by elapsed steps; ended=True clears them
        and the network's activity afterwards, for the next episode.
        """
        environment = self._place(environment)
        values = array("d", bytes(8 * len(self._critics)))
        for name, error in (errors.items() if isinstance(errors, Mapping) else ((CriticSet.OWN, errors),)):
            values[self._critics.position(name)] = error
        if not all(map(isfinite, values)):
            raise ValueError("errors must be finite")
        model = self._models[environment]
        here = self._here(environment) if _lends_layers(model) else (self._agent.number, whole(0), whole(0), whole(environment))
        self._checked(quick("agent_teach")(*here, *lend(values), real(elapsed_time(elapsed)),
                                           choice(bool(ended))), "learn")
        if ended:
            model.reset_state()

    def practise(self, environment: NativeEnvironment, turns: SupportsIndex) -> memoryview[float]:
        """Take many turns in native code, and return the rewards, an array of shape (turns, environments).

        In each turn every environment chooses one of all the actions, as
        select_action() does, environment answers them together, and each
        then learns, as report_reward() does. Where an episode ends, another
        begins with what the environment shows then. There are fewer turns
        where the environment ended them, and the actions chosen last then
        still wait for their rewards. Needs CPU networks that the library
        can run, and no callable action_features.
        """
        turns, rows = index(turns), len(self._models)
        if turns < 1:
            raise ValueError("turns must be positive")
        if self._action_features is not None or not all(map(_lends_layers, self._models)):
            raise ValueError("practise() needs networks and action features that the library can run")
        networks = array("Q", (self._numbers(row)[2] for row in range(rows)))
        # The environment's own code may give the agent or its networks others. These stay until the call is over.
        held, gained, taken = (self._agent, *map(_OWNED, self._models)), array("d", bytes(8 * turns * rows)), array("Q", (0,))
        status = quick("agent_practise")(held[0].number, *lend(networks), choice(self._threads), c_void_p(environment.address),
                                         *lend(gained), *lend(taken), None)
        for model in self._models:
            model._block_learner.continues = False
        environment.raise_failure()
        if status == _SETTING:
            for model in self._models:
                model._cpu_bindings(self._timing["dt"], recheck=True)
        if status not in (0, _CANCELLED, DIVERGED, RUNNING):
            raise ValueError(f"the environments must match the agent and give finite rewards: {explained(status)}")
        if status in (DIVERGED, RUNNING):
            self._checked(status)
        return turns_taken(gained, taken[0], rows)

    def _seen(self, environment: int) -> tuple[float, ...]:
        """The rates that the latest observation led to."""
        first = environment * (self._width + 1)
        return tuple(self._part(_FEATURES + 1)[first:first + self._width])

    def decision_features(self, *, environment: SupportsIndex = 0) -> tuple[float, ...]:
        """Return the pending decision's hidden activity for an additional readout."""
        first = self._pending(environment) * (self._width + 1)
        return tuple(self._features[first:first + self._width])

    def report_reward(self, reward: float, next_inputs: NetworkFrames | None = None, *, terminated: bool = False,
                      truncated: bool = False, environment: SupportsIndex = 0,
                      streams: Mapping[str, float] | None = None, elapsed: float = 1.0) -> float:
        """Apply one TD update and return the error that taught the policy. Advance only when bootstrapping.

        streams gives the other critics' rewards by stream name. elapsed is how
        much time the transition took, counted in the steps gamma discounts.
        """
        environment = self._place(environment)
        if self._stage(environment) != _PENDING:
            raise self._out_of_turn(UNSTARTED, "reward")
        rewards, elapsed = self._critics.rewards(reward, streams), elapsed_time(elapsed)
        if not terminated and next_inputs is None:
            raise ValueError("next_inputs are required to bootstrap the transition")
        ending = _ENDED if terminated else _BROKEN_OFF if truncated else _OPEN
        model = self._models[environment]
        if _lends_layers(model):
            self._went(quick("agent_reward")(
                *self._here(environment), choice(self._threads), *lend(rewards), real(elapsed), choice(ending),
                *self._frames(model, None if terminated else next_inputs), *self._lent_delta), environment, "reward")
        else:
            activity = (*_LENT_NOTHING, *_LENT_NOTHING) if next_inputs is None or terminated else self._shown_by(model, next_inputs)
            status = quick("actor_reward_shown")(*self._lent_actor, whole(environment), *lend(rewards), real(elapsed), choice(ending),
                                                 *activity, *self._lent_delta)
            if not status and ending != _OPEN:
                model.reset_state()
            self._checked(status, "reward")
        return self._delta[0]

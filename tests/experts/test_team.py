"""Learners that take turns, sleep, wake, and still learn from rewards that come late."""

from __future__ import annotations

from array import array
from copy import deepcopy
import pickle
from random import Random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest
from unittest.mock import patch

from elisa_learn import ActorCritic, Critic, MultilayerGLE
from elisa_learn.experts import ExpertTeam
from reinforcement.reference_actor import critic, critic_traces, policy

if TYPE_CHECKING:
    from elisa_learn import ActionDecision
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.1, "tau_m": 0.1, "tau_r": 0.1}
SLOW: Dynamics = {"dt": 0.1, "tau_m": 1.0, "tau_r": 1.0}


def learner(inputs: int, actions: int, *, seed: int = 0, width: int = 8, timing: Dynamics = TIMING,
            **options: Any) -> ActorCritic:
    settings = dict(actor_learning_rate=0.2, critic_learning_rate=0.2, gamma=0.9)
    return ActorCritic(MultilayerGLE.from_widths(1, [inputs, width, 1], seed=seed), actions, seed=seed, **timing,
                       **{**settings, **options})


def frame(*values: float) -> list[list[list[float]]]:
    return [[list(map(float, values))]]


class Forced:
    """A router that does as it is told."""

    def __init__(self, turns: list[int], count: int = 2) -> None:
        self.choices, self._turns, self.errors = count, iter(turns), {}
        self.rewards = []

    def select_action(self, inputs: list[list[list[float]]] | None = None, *,
                      available_actions: list[int] | None = None, environment: int = 0) -> Any:  # noqa: ANN401 - has an action
        self.offered = available_actions
        choice = type("Choice", (), {})()
        choice.action = next(self._turns) if available_actions is None else available_actions[0]
        return choice

    def report_reward(self, reward: float, next_inputs: list[list[list[float]]] | None = None,
                      **options: object) -> None:
        self.rewards.append(reward)

    def rest(self, *, environment: int = 0) -> None:
        pass


class SleepTests(unittest.TestCase):
    def activity(self, way: str, **options: Any) -> tuple[list[float], list[float], ExpertTeam]:
        """Expert zero's activity when it falls asleep, and when it wakes three steps later."""
        experts = [learner(2, 2, seed=place, timing=SLOW) for place in range(2)]
        team = ExpertTeam(experts, Forced([0, 0, 1, 1, 1, 0]), sleep=way, **options)
        soma, inputs = experts[0]._models[0]._layers[0].soma, frame(1, -1)
        seen = []
        expected = experts[0].select_action

        def spy(inputs: list[list[list[float]]] | None = None, **rest: Any) -> ActionDecision:
            seen.append(list(soma))
            return expected(inputs, **rest)

        experts[0].select_action = spy
        team.select_action(inputs)
        for step in range(5):
            team.report_reward(0.0, frame(0.5, step), elapsed=1.0)
            if step == 1:
                before = list(soma)
            team.select_action()
        return before, seen[-1], team

    def test_an_expert_wakes_as_its_sleep_says(self) -> None:
        before, after, team = self.activity("freeze")
        self.assertEqual(after, before)
        self.assertEqual(team.usage, [3, 3])
        self.assertEqual(self.activity("reset")[1], [0.0] * 8)
        before, after, _ = self.activity("decay", half_life=3.0)
        for start, end in zip(before, after):
            self.assertAlmostEqual(end, start / 2, places=5)
        before, after, _ = self.activity("slow", slowdown=2)
        self.assertNotEqual(after, before)
        before, after, _ = self.activity("slow", slowdown=4)
        self.assertEqual(after, before)

    def test_an_event_wakes_an_expert(self) -> None:
        experts, router = [learner(2, 2, seed=place) for place in range(2)], Forced([0] * 3)
        team = ExpertTeam(experts, router, wake={1: lambda seen: seen[0][0][0] > 0.5})
        team.select_action(frame(0, 0))
        self.assertEqual((team.acting(), router.offered), (0, None))
        team.report_reward(0.0, frame(1, 0))
        team.select_action()
        self.assertEqual((team.acting(), router.offered), (1, [1]))
        team.report_reward(0.0, terminated=True)
        self.assertIsNone(team.acting())
        with self.assertRaisesRegex(RuntimeError, "select"):
            team.report_reward(0.0, terminated=True)

    def test_a_late_reward_finds_an_expert_that_sleeps(self) -> None:
        """The first expert's choice is paid for two steps after it went to sleep, as if it had stayed awake."""
        changes = []
        for turns in ([0, 1, 1], [0, 0, 0]):
            experts = [learner(2, 2, seed=1, lambda_actor=0.8, lambda_critic=0.8, gamma=0.9,
                               hidden_learning_rate=0.1, lambda_hidden=0.8) for _ in range(2)]
            for expert in experts:
                policy(expert)[:] = array("d", [0.1, -0.2] * 9)
            team = ExpertTeam(experts, Forced(turns))
            before = list(policy(experts[0]))
            hidden = list(experts[0]._models[0]._layers[0].weights)
            team.select_action(frame(1, 0))
            team.report_reward(0.0, frame(0, 0))
            for step in range(2):
                team.select_action()
                team.report_reward(float(step), frame(0, 0), terminated=step == 1)
            after = policy(experts[0])
            changes.append((max(abs(new - old) for new, old in zip(after, before)),
                            max(abs(new - old) for new, old in
                                zip(experts[0]._models[0]._layers[0].weights, hidden))))
        for asleep, awake in zip(*changes):
            self.assertGreater(asleep, 0.2 * awake)
        self.assertGreater(changes[0][1], 0.0)

    def test_learning_from_errors_is_one_step_of_the_rule(self) -> None:
        one = learner(2, 2, lambda_actor=0.5, lambda_critic=0.5, gamma=0.9)
        one.select_action(frame(1, 0))
        one.report_reward(0.0, frame(0, 1))
        trace, weights = list(critic_traces(one)), list(critic(one))
        one.learn_from(2.0, elapsed=3.0)
        for old, kept, weight, new in zip(trace, critic_traces(one), weights, critic(one)):
            self.assertAlmostEqual(kept, 0.9 ** 3 * 0.5 * old)
            self.assertAlmostEqual(new, weight + 0.2 * 2.0 * kept)
        one.learn_from({"reward": 0.0}, ended=True)
        self.assertEqual(set(critic_traces(one)), {0.0})
        self.assertEqual(one.errors.keys(), {"reward"})
        with self.assertRaisesRegex(ValueError, "critic"):
            one.learn_from({"boredom": 1.0})
        with self.assertRaisesRegex(ValueError, "finite"):
            one.learn_from(float("nan"))


class LearningTests(unittest.TestCase):
    """Two rooms want opposite answers, and each expert starts out able to learn only what one head can hold."""

    def play(self, agent: ExpertTeam, episodes: int, generator: Random) -> float:
        earned = []
        for _ in range(episodes):
            room, cue = generator.randrange(2), generator.choice((-1.0, 1.0))
            action = agent.select_action(frame(room, 1 - room, cue)).action
            right = int((cue > 0) != (room == 1))
            reward = 1.0 if action == right else -1.0
            agent.report_reward(reward, terminated=True)
            earned.append(reward)
        return sum(earned[-200:]) / 200

    def test_a_team_learns_to_share_the_work(self) -> None:
        experts = [learner(3, 2, seed=place, width=2) for place in (1, 2)]
        team = ExpertTeam(experts, learner(3, 2, seed=3, width=8))
        self.assertGreater(self.play(team, 3000, Random(1)), 0.75)

    def test_teams_of_teams(self) -> None:
        earned = []
        for seed in (0, 10, 20):
            inner = ExpertTeam([learner(3, 2, seed=seed + place, width=2) for place in (1, 2)],
                               learner(3, 2, seed=seed + 3))
            team = ExpertTeam([inner, learner(3, 2, seed=seed + 4, width=2)], learner(3, 2, seed=seed + 5))
            earned.append(self.play(team, 3000, Random(seed)))
            self.assertEqual(sum(team.usage), 3000)
            self.assertEqual(sum(inner.usage), team.usage[0])
        self.assertGreater(sorted(earned)[1], 0.9)

    def test_a_dear_expert_is_left_alone(self) -> None:
        team = ExpertTeam([learner(3, 2, seed=1), learner(3, 2, seed=2)], learner(3, 2, seed=3), price=0.5,
                          costs=[1.0, 0.0])
        self.play(team, 1500, Random(3))
        before = team.usage[0]
        self.play(team, 200, Random(4))
        self.assertLess(team.usage[0] - before, 40)

    def test_a_saved_team_goes_on(self) -> None:
        """In the middle of an episode, with the learners carried over as they are."""
        team = ExpertTeam([learner(3, 2, seed=1), learner(3, 2, seed=2)], learner(3, 2, seed=3), sleep=["slow", "decay"], price=0.25)
        generator = Random(5)
        seen = [frame(*(generator.random() for _ in range(3))) for _ in range(40)]
        team.select_action(seen[0])
        for place in range(1, 20):
            team.report_reward(generator.random(), seen[place])
            team.select_action()
        team.report_reward(1.0, seen[20])
        learners = deepcopy((team.experts, team.router))
        again = ExpertTeam(*learners)
        with TemporaryDirectory() as folder:
            path = f"{folder}/team"
            team.save(path)
            again.restore(path)
            with self.assertRaisesRegex(ValueError, "number of experts"):
                ExpertTeam(learners[0][:1], learner(3, 1)).restore(path)
        self.assertEqual((again.acting(), again.usage), (team.acting(), team.usage))
        with self.assertRaisesRegex(ValueError, "inputs"):
            again.select_action()
        self.assertEqual(again.select_action(seen[20]).action, team.select_action().action)
        for place in range(21, 40):
            self.assertEqual(again.report_reward(0.5, seen[place]), team.report_reward(0.5, seen[place]))
            self.assertEqual(again.select_action(), team.select_action())
        self.assertEqual(again.usage, team.usage)

    def test_what_a_learner_raises_reaches_the_caller(self) -> None:
        experts = [learner(3, 2, seed=1), learner(3, 2, seed=2)]
        team = ExpertTeam(experts, learner(3, 2, seed=3), wake={0: lambda seen: seen[0][0][0] / 0.0})
        with self.assertRaises(ZeroDivisionError):
            team.select_action(frame(1, 0, 0))
        team = ExpertTeam(experts, Forced([5]))
        with self.assertRaisesRegex(ValueError, "does not have"):
            team.select_action(frame(1, 0, 0))

    def pair(self) -> list[ExpertTeam]:
        """The same team twice: one that the library runs in one call, and one whose learners it asks by callbacks."""
        teams = []
        for _ in range(2):
            options: dict[str, Any] = dict(environments=2, lambda_actor=0.8, lambda_critic=0.7, hidden_learning_rate=0.05,
                                           lambda_hidden=0.8, timing=SLOW, critics={"novelty": Critic(0.5, 0.3, "novelty"), "far": Critic(0.99, 0.1)})
            teams.append(ExpertTeam([learner(3, 2, seed=1, **options), learner(3, 2, seed=2, **options)],
                                    learner(3, 2, seed=3, **options), sleep=["slow", "decay"], half_life=2.0, slowdown=2,
                                    price=0.1, wake={1: lambda seen: seen[0][0][0] > 0.8}, environments=2))
        asked = patch.object(teams[1], "_members", return_value=None)
        asked.start()
        self.addCleanup(asked.stop)
        self.assertIsNotNone(teams[0]._members(1))
        return teams

    def test_one_call_does_what_the_callbacks_do(self) -> None:
        teams, generator = self.pair(), Random(8)
        shown = [frame(*(generator.random() for _ in range(3))) for _ in range(400)]
        for turn in range(200):
            place, ended = turn % 2, turn // 2 % 9 == 8
            told = []
            for team in teams:
                fresh = team._seen[place] is None
                decision = team.select_action(shown[turn] if fresh else None, environment=place,
                                              available_actions=[1, 0] if turn % 7 == 0 else None)
                delta = team.report_reward(turn % 5 - 2.0, shown[turn + 200], streams={"novelty": turn % 3}, elapsed=1.0 + turn % 2,
                                           terminated=ended and turn % 4 == 0, truncated=ended, environment=place)
                told.append((decision, delta, team.acting(environment=place), team.usage, team.errors))
            self.assertEqual(*told)
        for one, other in zip(*([*team.experts, team.router] for team in teams)):
            self.assertEqual([model.state_dict() for model in one._models], [model.state_dict() for model in other._models])
            self.assertEqual((one.actor_weights, one.critic_weights), (other.actor_weights, other.critic_weights))
        self.assertGreater(min(teams[0].usage), 0)

    def test_one_call_refuses_as_the_callbacks_do(self) -> None:
        for team in self.pair():
            with self.assertRaisesRegex(RuntimeError, "select an action"):
                team.report_reward(1.0, frame(1, 0, 0))
            team.select_action(frame(1, 0, 0))
            with self.assertRaisesRegex(RuntimeError, "report the previous"):
                team.select_action()
            with self.assertRaisesRegex(ValueError, "next_inputs"):
                team.report_reward(1.0)
            with self.assertRaisesRegex(ValueError, "finite"):
                team.report_reward(float("nan"), frame(1, 0, 0))

    def test_a_wrong_menu_leaves_the_turn_open(self) -> None:
        team = self.pair()[0]
        with self.assertRaisesRegex(ValueError, "distinct"):
            team.select_action(frame(1, 0, 0), available_actions=[2])
        self.assertEqual(team.select_action(available_actions=[1]).action, 1)

    def test_learners_that_share_a_network_are_asked(self) -> None:
        experts = [learner(3, 2, seed=1), learner(3, 2, seed=2)]
        experts[1]._models = experts[0]._models
        self.assertIsNone(ExpertTeam(experts, learner(3, 2, seed=3))._members(0))

    def test_a_method_put_on_one_learner_is_asked(self) -> None:
        experts = [learner(3, 2, seed=seed) for seed in (1, 2)]
        team, asked = ExpertTeam(experts, learner(3, 2, seed=3)), []
        self.assertIsNotNone(team._members(0))
        plain = experts[0].select_action

        def watched(*arguments: Any, **options: Any) -> Any:  # noqa: ANN401 - as the learner takes them
            asked.append(arguments)
            return plain(*arguments, **options)

        experts[0].select_action = experts[1].select_action = watched  # type: ignore[method-assign]
        team.select_action(frame(1, 0, 0))
        self.assertEqual(len(asked), 1)

    def test_learners_whose_critics_read_other_streams_are_asked(self) -> None:
        experts = [learner(3, 2, seed=seed, critics={"far": Critic(0.9, 0.1, stream)}) for seed, stream in ((1, "reward"), (2, "far"))]
        self.assertIsNone(ExpertTeam(experts, learner(3, 2, seed=3, critics={"far": Critic(0.9, 0.1)}))._members(0))

    def test_a_copied_or_pickled_team_goes_on(self) -> None:
        team = ExpertTeam([learner(3, 2, seed=seed) for seed in (1, 2)], learner(3, 2, seed=3), sleep="decay")
        team.select_action(frame(1, 0, 0))
        others = [deepcopy(team), pickle.loads(pickle.dumps(team))]
        ended = [(each.report_reward(1.0, frame(0, 1, 0)), each.select_action(), each.usage, each.acting()) for each in (team, *others)]
        self.assertEqual(ended, ended[:1] * 3)

    def test_bad_teams_are_refused(self) -> None:
        experts = [learner(3, 2), learner(3, 2)]
        wrong: dict[str, Any]
        for wrong in (dict(sleep="deeply"), dict(sleep=["reset"]), dict(half_life=0.0), dict(costs=[1.0])):
            with self.assertRaises(ValueError):
                ExpertTeam(experts, learner(3, 2), **wrong)
        with self.assertRaisesRegex(ValueError, "router"):
            ExpertTeam(experts, learner(3, 3))


if __name__ == "__main__":
    unittest.main()

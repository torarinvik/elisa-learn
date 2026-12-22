"""Rewards that train deep networks, action features, and many environments at once."""
from array import array
from math import dist, exp, log, tanh
from random import Random
from types import SimpleNamespace
import unittest

from elisa_learn import ActorCritic, BatchActorCritic, DenseGLE, MultilayerGLE

STEP = dict(dt=0.125, tau_m=0.5, tau_r=0.5)
GAMMA, TRACE = 0.8, 0.5
INPUTS, MIDDLE, TOP, ACTIONS = 2, 3, 4, 2


def network(rows=1, seed=4):
    generator = Random(seed)
    layers = [DenseGLE(rows, inputs, outputs, [generator.uniform(-1, 1) for _ in range(inputs * outputs)],
                       bias=[generator.uniform(-0.5, 0.5) for _ in range(outputs)], activation=activation)
              for inputs, outputs, activation in ((INPUTS, MIDDLE, "tanh"), (MIDDLE, TOP, "tanh"), (TOP, 1, "linear"))]
    return MultilayerGLE(layers)


def observations(count, rows=1, seed=9):
    generator = Random(seed)
    return [[[generator.uniform(-1, 1) for _ in range(rows * INPUTS)] for _ in range(steps)]
            for steps in [3, 1, 2, 2, 1][:count]]


def rates(parameters, frames):
    """The second layer's last rates, in double precision. Looking ahead by tau_m, rates follow the drive."""
    first, second = parameters[:MIDDLE * (INPUTS + 1)], parameters[MIDDLE * (INPUTS + 1):]
    below = [tanh(first[MIDDLE * INPUTS + n] + sum(first[n * INPUTS + i] * v for i, v in enumerate(frames[-1])))
             for n in range(MIDDLE)]
    return [tanh(second[TOP * MIDDLE + n] + sum(second[n * MIDDLE + i] * v for i, v in enumerate(below)))
            for n in range(TOP)]


def flat(model, layers=2):
    return [value for layer in model.layers[:layers] for value in (*layer.weights, *layer.bias)]


class DeepCredit(unittest.TestCase):
    def check_slopes(self, agent, traces, parameters, log_probability):
        nudge = 1e-5
        for position, recorded in enumerate(traces):
            ends = []
            for sign in (1, -1):
                moved = list(parameters)
                moved[position] += sign * nudge
                ends.append(log_probability(moved))
            self.assertAlmostEqual(recorded, (ends[0] - ends[1]) / (2 * nudge), places=4)
        self.assertGreater(max(map(abs, traces)), 0.01)

    def test_traces_of_both_layers_are_slopes_of_the_choices_log_probability(self):
        model = network()
        agent = ActorCritic(model, ACTIONS, **STEP, gamma=GAMMA, actor_learning_rate=0.0, critic_learning_rate=0.0,
                            hidden_learning_rate=0.1, lambda_hidden=TRACE, seed=2)
        generator = Random(1)
        heads = [generator.uniform(-2, 2) for _ in range(ACTIONS * (TOP + 1))]
        agent._native._readout[:] = array("d", heads)
        seen, chosen = observations(3), []
        for position, frames in enumerate(seen):
            chosen.append(agent.select_action(frames if not position else None).action)
            if position + 1 < len(seen):
                agent.report_reward(0.0, seen[position + 1], elapsed=2.0)

        def log_probability(parameters):
            total = 0.0
            for age, (frames, action) in enumerate(zip(reversed(seen), reversed(chosen))):
                values = (*rates(parameters, frames), 1.0)
                scores = [sum(w * v for w, v in zip(heads[a * (TOP + 1):], values)) for a in range(ACTIONS)]
                total += (GAMMA ** 2 * TRACE) ** age * (scores[action] - log(sum(map(exp, scores))))
            return total

        self.check_slopes(agent, agent._environments[0].hidden["eligibility"], flat(model), log_probability)

    def test_a_layer_that_scores_each_action_is_taught_through_its_scores(self):
        model = network()
        agent = ActorCritic(model, ACTIONS, **STEP, gamma=GAMMA, actor_learning_rate=0.0, critic_learning_rate=0.0,
                            hidden_learning_rate=0.1, lambda_hidden=TRACE, record_layer=0, action_features=1, seed=2)
        shared = [0.7, -1.3]
        agent._native._readout[:] = array("d", shared)
        frames, = observations(1)
        action = agent.select_action(frames).action

        def log_probability(parameters):
            values = rates(parameters, frames)
            scores = [sum(w * v for w, v in zip(shared, values[a * 2:])) for a in range(ACTIONS)]
            return scores[action] - log(sum(map(exp, scores)))

        self.check_slopes(agent, agent._environments[0].hidden["eligibility"], flat(model), log_probability)

    def test_no_reward_moves_the_hidden_layers_further_than_the_limit(self):
        def move(**options):
            model = network()
            before = flat(model)
            agent = ActorCritic(model, ACTIONS, **STEP, actor_learning_rate=0.0, critic_learning_rate=0.0,
                                hidden_learning_rate=10.0, **options)
            agent._native._readout[:] = array("d", range(ACTIONS * (TOP + 1)))
            agent.select_action(observations(1)[0])
            agent.report_reward(3.0, terminated=True)
            return [new - old for new, old in zip(flat(model), before)]

        free, held = move(), move(hidden_update_limit=0.25)
        self.assertGreater(dist(free, [0] * len(free)), 1.0)
        self.assertAlmostEqual(dist(held, [0] * len(held)), 0.25, places=5)
        scale = dist(free, [0] * len(free)) / 0.25
        for wide, narrow in zip(free, held):
            self.assertAlmostEqual(wide, narrow * scale, places=4)
        self.assertEqual(move(hidden_update_limit=1e9), free)


class ManyEnvironments(unittest.TestCase):
    SETTINGS = dict(**STEP, gamma=GAMMA, actor_learning_rate=0.2, critic_learning_rate=0.1, lambda_actor=0.6,
                    lambda_critic=0.7, hidden_learning_rate=0.05, lambda_hidden=TRACE, hidden_update_limit=0.5)

    def test_one_row_learns_what_one_environment_learns(self):
        seen = observations(5)
        rewards = [0.5, -1.0, 2.0, 1.0]
        batch = BatchActorCritic(network(), ACTIONS, 1, **self.SETTINGS, seed=3)
        actions = [batch.start(seen[0])[0]]
        for step, reward in enumerate(rewards):
            batch.step([reward], seen[step + 1], elapsed=[1.5])
            actions.append(batch.actions[0])

        model = network()
        single = ActorCritic(model, ACTIONS, **self.SETTINGS)
        self.follow(single, seen, rewards, actions)
        for own, other in zip(flat(model), flat(batch.network)):
            self.assertAlmostEqual(own, other, places=5)
        for own, other in zip(sum(single.actor_weights, ()), sum(batch.actor_weights, ())):
            self.assertAlmostEqual(own, other, places=5)
        self.assertNotEqual(flat(model), flat(network()))

    def follow(self, single, seen, rewards, actions):
        """Play the same episode in the single learner, whose draws are replaced by ones that pick the same actions."""
        draws = iter([0.0 if action == 0 else 0.999999 for action in actions])
        single._random = SimpleNamespace(random=lambda: next(draws))
        for step, (reward, action) in enumerate(zip(rewards, actions)):
            self.assertEqual(single.select_action(seen[0] if step == 0 else None).action, action)
            single.report_reward(reward, seen[step + 1], elapsed=1.5)

    def test_rows_keep_their_own_credit_and_share_their_layers(self):
        batch = BatchActorCritic(network(), ACTIONS, 3, **self.SETTINGS, seed=3)
        batch.start(observations(1, rows=3)[0])
        # The traces of the hidden weights and biases end the agent's cells, one environment after another.
        size = sum(len(layer.weights) + len(layer.bias) for layer in batch.network.layers[:-1])
        rows = [list(batch._cells[len(batch._cells) - (3 - row) * size:][:size]) for row in range(3)]
        batch.step([1.0, 0.0, -1.0], observations(2, rows=3)[1], [False, True, False])
        self.assertEqual(len({tuple(row) for row in rows}), 3 if any(map(any, rows)) else 1)
        before = flat(batch.network)
        for _ in range(4):
            batch.step([1.0, 0.5, -1.0], observations(2, rows=3)[1])
        self.assertNotEqual(flat(batch.network), before)
        batch.start(observations(1, rows=3)[0])
        self.assertEqual(len(batch.actions), 3)

    def test_rewards_teach_a_batch_which_input_matters(self):
        """One input says which action pays. A frozen hidden layer that ignores it can only guess."""
        def play(rate):
            hidden = DenseGLE(1, 2, 4, [0.0, 1.0] * 4, activation="tanh")
            model = MultilayerGLE([hidden, DenseGLE(1, 4, 1, [0.0] * 4)])
            batch = BatchActorCritic(model, 2, 16, **STEP, gamma=0.9, actor_learning_rate=0.2,
                                     critic_learning_rate=0.1, hidden_learning_rate=rate, seed=1)
            generator, right = Random(0), []
            ended = array("I", [1] * 16)

            def frame():
                cues = [generator.choice((-1.0, 1.0)) for _ in range(16)]
                return cues, [[value for cue in cues for value in (cue, generator.uniform(-1, 1))]]

            cues, seen = frame()
            batch.start(seen)
            for _ in range(400):
                hits = [1.0 if (cue > 0) == bool(action) else -1.0 for cue, action in zip(cues, batch.actions)]
                right.append(sum(hit > 0 for hit in hits) / 16)
                cues, seen = frame()
                batch.step(hits, seen, ended)
            return sum(right[-50:]) / 50

        self.assertLess(play(0.0), 0.6)
        self.assertGreater(play(0.2), 0.9)


if __name__ == "__main__":
    unittest.main()

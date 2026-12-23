"""The first-run experiment stays reproducible and reflects delayed credit."""

from __future__ import annotations

import unittest

from elisa_learn import build_fingerprint
from elisa_learn._quickstart.delayed_reward import Settings, compare
from elisa_learn._quickstart.playground import _settings


class DelayedRewardQuickstart(unittest.TestCase):
    def test_matched_seeds_show_a_difference_when_reward_is_delayed(self) -> None:
        settings = Settings()
        result = compare(settings)
        self.assertEqual(result["build"], build_fingerprint("cpu"))
        self.assertEqual(result["seeds"], list(range(5)))
        no_trace, with_trace = result["series"]
        self.assertEqual(no_trace["mean_probability"], [0.5] * (settings.episodes + 1))
        self.assertEqual(with_trace["mean_probability"][0], 0.5)
        self.assertGreater(with_trace["mean_probability"][-1], 0.9)
        self.assertEqual(compare(settings)["series"], result["series"])

    def test_both_learners_learn_the_same_way_with_immediate_reward(self) -> None:
        no_trace, with_trace = compare(Settings(delay=0))["series"]
        self.assertEqual(no_trace["probability_by_seed"], with_trace["probability_by_seed"])
        self.assertGreater(no_trace["mean_probability"][-1], 0.9)

    def test_live_request_uses_the_same_settings_and_rejects_extra_work(self) -> None:
        self.assertEqual(_settings("delay=6&episodes=20&trace_decay=0.8&seed=10"), Settings(6, 20, 0.8, 10))
        for query in ("delay=13&episodes=20&trace_decay=0.8&seed=10", "delay=0&episodes=101&trace_decay=0.8&seed=10",
                      "delay=0&episodes=20&trace_decay=nan&seed=10", "delay=0&episodes=20&trace_decay=0.8&seed=10&seed=11"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                _settings(query)

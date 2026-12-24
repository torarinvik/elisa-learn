"""Models of a world saved from Python are those that the library loads, and the other way round."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unittest

from elisa_learn.models import WorldModel

BATCH, STEPS = 2, 3
SEEN = [[[0.5, None], [-1.0, 0.25]], [[0.75, 1.0], [0.0, -0.5]], [[None, 0.5], [1.0, 1.0]], [[0.25, 0.0], [-0.5, None]]]
# A number of its own for every setting, so that no two can change places unnoticed.
COMMON: dict[str, Any] = dict(state=3, hidden=(5, 4), batch=BATCH, floor=0.0625, withhold=0.125, seed=11, dt=0.5, tau_m=0.75,
                              tau_r=0.625, weight_decay=0.03125)
KINDS: tuple[dict[str, Any], ...] = (
    dict(actions=4, optimizer="adam", betas=(0.875, 0.9375), epsilon=0.015625),
    dict(actions=4, futures=2, timed=True, optimizer="sgd", momentum=0.25, nesterov=True),
    dict(action_width=1, optimizer="sgd", momentum=0.25),
    dict(action_width=1, futures=3, optimizer="sgd"),
)


def _lived(model: WorldModel, timed: bool) -> list[Any]:
    """Learn from a block, follow the world for a step, and say all that came of it."""
    actions: list[Any] = [0, 3, None, 1, 2, 0] if model.actions.discrete else [[0.5], [1.0], None, [-1.0], [0.0], [0.25]]
    losses = model.learn(SEEN, actions, eta=0.01, rewards=[0.5, 1.0, None, 0.0, 0.25, 1.0], ended=[0, 0, 1, 0, 0, 1],
                         elapsed=[1.0, 2.0, 0.5] if timed else None)
    model.predict(actions[0], 2.0 if timed else 1.0)
    likelihood = model.correct([0.5, None])
    return [losses, likelihood, model.belief(), model.network.state_dict()]


class WorldFileTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "world"

    def test_a_loaded_model_goes_on_where_the_saved_one_was(self) -> None:
        for kind in KINDS:
            with self.subTest(kind=kind):
                model, timed = WorldModel(2, **COMMON, **kind), kind.get("timed", False)
                _lived(model, timed)
                model.save(self.path)
                found = WorldModel.load(self.path, threads=2)
                self.assertEqual((found.observation_width, found.state, found.timed), (2, 3, timed))
                self.assertEqual((found.actions.discrete, found.actions.width), (model.actions.discrete, model.actions.width))
                self.assertEqual((found.floor, found.withhold), (0.0625, 0.125))
                self.assertEqual(found.belief(), model.belief())
                self.assertEqual(found._memory.tobytes(), model._memory.tobytes())
                for name in ("dt", "tau_m", "tau_r", "weight_decay", "momentum", "second_decay", "epsilon", "nesterov", "adam"):
                    self.assertEqual(getattr(found._rule, name), getattr(model._rule, name), name)
                self.assertEqual(found.network.state_dict(), model.network.state_dict())
                for _ in range(2):
                    self.assertEqual(_lived(found, timed), _lived(model, timed))

    def test_a_model_saves_what_its_owner_changed(self) -> None:
        model = WorldModel(2, actions=4, **COMMON)
        model.floor, model.withhold = 0.5, 0.25
        model.network.layers[0].weights[0], model.network.layers[1].activation = 7.5, "relu"
        model.save(self.path)
        found = WorldModel.load(self.path)
        self.assertEqual((found.floor, found.withhold, found.network.layers[0].weights[0]), (0.5, 0.25, 7.5))
        self.assertEqual([layer.activation for layer in found.network.layers], ["tanh", "relu", "linear"])
        self.assertEqual(_lived(found, False), _lived(model, False))

    def test_what_is_no_model_is_refused(self) -> None:
        self.path.write_bytes(b"nothing of the kind")
        with self.assertRaises(ValueError):
            WorldModel.load(self.path)
        with self.assertRaises(OSError):
            WorldModel.load(self.path.with_name("missing"))


if __name__ == "__main__":
    unittest.main()

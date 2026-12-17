"""Compare one native sequence with individually scheduled training routes."""

import unittest
from array import array

from elisa_latent_equilibrium import _cpu
from elisa_latent_equilibrium._credit._buffers import zeros

from .test_network import INPUTS, OUTPUTS, ROWS, noise, parameters, team


def indices(count):
    return array("I", [0]) * count


class NativeRouteTests(unittest.TestCase):
    def exercise(self, count, keep, accumulate, **options):
        native = team(keep, count, **options)
        reference = team(keep, count, **options)
        router = native.router
        router._make_room((1, ROWS))
        eta, weight_keep, momentum, nesterov, adam = router._pace(0.001)
        for expert in native.experts:
            expert._pace(0.001)
        update = {"eta": eta, "weight_keep": weight_keep, "momentum": momentum,
                  "nesterov": nesterov, "adam": adam}
        layers, models, layout = native._bound()
        router_layers, router_models = router.network._cpu_bindings(1.0)
        places = ROWS * keep
        choice = {**native._choice, "chosen": indices(places), "shares": zeros(places), "places": indices(places)}
        grouped = {"inputs": zeros(places * INPUTS), "answers": zeros(places * OUTPUTS),
                   "signals": zeros(places * OUTPUTS), "below": zeros(places * INPUTS), "worth": zeros(places)}
        experts = {"depths": layout["depths"], "awake": native._awake, "rates": zeros(places * max(native._widths)),
                   "gradients": native._gradients, "steps": indices(count), "pending": indices(count),
                   "active": indices(count), "nested": indices(count)}
        size = sum(len(layer["weights"]) + len(layer["bias"]) for layer in router_layers)
        work = {"timing": router._block, "normalization": router._batch, "rates": router._rates,
                "gradients": zeros(size), "credit": zeros(count * ROWS), "below": zeros(ROWS * INPUTS)}
        routes = []
        for index in range(6):
            explore = accumulate and bool(index % 2)
            routes.append({"inputs": noise(ROWS * INPUTS, index), "signals": noise(ROWS * OUTPUTS, index + 8),
                           "answers": zeros(ROWS * OUTPUTS), "below": zeros(0 if explore else ROWS * INPUTS),
                           "explore": explore, "update": explore or not accumulate})
        arguments = layers, models, router_layers, router_models
        buffers = choice, grouped, experts, work, update, native._seed, 0
        self.assertFalse(_cpu.train_routes(*arguments, [{**routes[0], "update": False}], *buffers))
        self.assertTrue(_cpu.train_routes(*arguments, routes, *buffers))
        for route in routes:
            answers = reference.rows(route["inputs"], explore=route["explore"])
            self.assertEqual(route["answers"], array("f", answers))
            below = reference.backward(route["signals"], input_signals=bool(route["below"]))
            if below is not None:
                self.assertEqual(route["below"], array("f", below))
            if route["update"]:
                reference.step(0.001)
        for name in ("chosen", "shares", "places", "starts"):
            self.assertEqual(choice[name], reference._choice[name])
        self.assertEqual(parameters(native), parameters(reference))
        self.assertEqual(list(experts["steps"]), [expert.network._adam_steps for expert in reference.experts])
        self.assertFalse(any(experts["gradients"]))
        self.assertFalse(any(work["gradients"]))

    def test_multiple_updates(self):
        self.exercise(3, 2, False)

    def test_sparse_accumulation(self):
        self.exercise(32, 2, True, optimizer="adam")

    def test_single_choice_leaves_router_unchanged(self):
        self.exercise(8, 1, True, momentum=0.8)

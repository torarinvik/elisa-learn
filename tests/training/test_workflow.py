"""Initialization, saving, copying, inference, epoch loops and learning-rate schedules."""
from array import array
import contextlib
import copy
import io
from math import isfinite, sqrt
import os
from pathlib import Path
import pickle
from random import Random
import tempfile
import unittest

from elisa_learn import (DenseGLE, GLEPopulation, MultilayerGLE, available_devices, cosine_decay,
                                      cosine_restarts, exponential_decay, linear_decay, present, reduce_on_plateau,
                                      step_decay, warmup)


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
SETTINGS = dict(dt=.1, tau_m=.4, tau_r=.3)
BATCH, WIDTHS, STEPS = 2, (3, 5, 2), 10


def frames(seed, width, steps=STEPS):
    random = Random(seed)
    return [[[random.uniform(-1, 1) for _ in range(width)] for _ in range(BATCH)] for _ in range(steps)]


def network(seed=1):
    return MultilayerGLE([
        DenseGLE.initialized(BATCH, WIDTHS[0], WIDTHS[1], activation="tanh", seed=seed),
        DenseGLE.initialized(BATCH, WIDTHS[1], WIDTHS[2], initialization="he", seed=seed + 1),
    ], device=DEVICE)


class DeviceTests(unittest.TestCase):
    def test_available_devices_list_the_cpu_first_and_the_device_under_test(self):
        devices = available_devices()
        self.assertEqual(devices[0], "cpu")
        self.assertIn(DEVICE, devices)
        self.assertTrue(set(devices) <= {"cpu", "metal", "cuda", "rocm"})
        self.assertIs(available_devices(), devices)


class DescriptionTests(unittest.TestCase):
    def test_the_public_names_are_exported_and_typed(self):
        import ast
        from importlib import import_module

        import elisa_learn as package
        stub = ast.parse(Path(package.__file__).with_name("__init__.pyi").read_text())
        declarations = {node.name for node in stub.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
        reexports = {alias.name: "." * node.level + node.module
                     for node in stub.body if isinstance(node, ast.ImportFrom) and node.module
                     for alias in node.names if alias.asname == alias.name}
        for name in package.__all__:
            self.assertTrue(hasattr(package, name), name)
            if name not in declarations:
                self.assertIn(name, reexports)
                source = import_module(reexports[name], package.__name__)
                self.assertIs(getattr(package, name), getattr(source, name))

    def test_the_stubs_give_each_method_the_defaults_it_has(self):
        """Every default a stub writes as a literal is the default of the same parameter in the code."""
        import ast
        import elisa_learn as package
        stubs = [path for path in Path(package.__file__).parent.rglob("*.pyi") if path.name != "_cpu.pyi"]
        owners = (node for path in stubs for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef))
        for owner in owners:
            implementation = getattr(package, owner.name, None)
            for method in (node for node in owner.body if isinstance(node, ast.FunctionDef)):
                implemented = getattr(implementation, method.name, None)
                if callable(implemented):
                    self.check_defaults(f"{owner.name}.{method.name}", method.args, implemented)

    def check_defaults(self, name, described, implemented):
        import ast
        import inspect
        positional = list(zip(described.args[len(described.args) - len(described.defaults):], described.defaults))
        keyword = [(argument, default) for argument, default in zip(described.kwonlyargs, described.kw_defaults)
                   if default is not None]
        parameters = inspect.signature(implemented).parameters
        # A method that passes keyword options on checks them where it passes them.
        forwarded = any(parameter.kind == parameter.VAR_KEYWORD for parameter in parameters.values())
        for argument, default in positional + keyword:
            if forwarded and argument.arg not in parameters:
                continue
            with contextlib.suppress(ValueError):
                self.assertEqual(parameters[argument.arg].default, ast.literal_eval(default), f"{name}({argument.arg})")

    def test_a_finalizer_releases_only_what_its_own_object_owns(self):
        """At shutdown Python finalizes objects in any order, so a native call in `__del__` may reach nothing but the
        object's own library and attributes: another object's native handle may already be freed."""
        import ast
        import elisa_learn as package

        def chain(node):
            names = []
            while isinstance(node, ast.Attribute):
                names, node = [node.attr, *names], node.value
            return [node.id, *names] if isinstance(node, ast.Name) else []
        for path in Path(package.__file__).parent.rglob("*.py"):
            finalizers = (node for node in ast.walk(ast.parse(path.read_text()))
                          if isinstance(node, ast.FunctionDef) and node.name == "__del__")
            for call in (node for finalizer in finalizers for node in ast.walk(finalizer)
                         if isinstance(node, ast.Call) and "elisa_" in ast.unparse(node.func)):
                where = f"{path.name}: {ast.unparse(call)}"
                self.assertEqual(chain(call.func)[:2], ["self", "_library"], where)
                self.assertEqual(len(chain(call.func)), 3, where)
                reached = [chain(node) for argument in call.args for node in ast.walk(argument)
                           if isinstance(node, ast.Attribute)]
                self.assertTrue(all(len(names) == 2 for names in reached if names[:1] == ["self"]), where)

    def test_repr_names_the_shape_and_device(self):
        self.assertEqual(repr(DenseGLE.initialized(BATCH, 3, 5, activation="tanh", seed=0)),
                         "DenseGLE(batch=2, inputs=3, outputs=5, activation='tanh')")
        self.assertEqual(repr(network()), f"MultilayerGLE(batch=2, widths=(3, 5, 2), "
                                          f"activations=('tanh', 'linear'), device={DEVICE!r})")
        population = GLEPopulation([network(seed).copy(device="cpu") for seed in (1, 2)], device=DEVICE)
        self.assertEqual(repr(population), f"GLEPopulation(networks=2, batch=2, widths=(3, 5, 2), device={DEVICE!r})")


class InitializationTests(unittest.TestCase):
    def test_glorot_weights_stay_within_their_limit_and_repeat_with_the_seed(self):
        layer = DenseGLE.initialized(1, 30, 20, seed=4)
        limit = sqrt(6 / 50)
        self.assertTrue(all(abs(weight) <= limit for weight in layer.weights))
        self.assertEqual(list(layer.weights), list(DenseGLE.initialized(1, 30, 20, seed=4).weights))
        self.assertNotEqual(list(layer.weights), list(DenseGLE.initialized(1, 30, 20, seed=5).weights))

    def test_he_weights_have_the_rectifier_deviation(self):
        layer = DenseGLE.initialized(1, 200, 100, initialization="he", seed=2)
        deviation = sqrt(sum(weight * weight for weight in layer.weights) / len(layer.weights))
        self.assertAlmostEqual(deviation, sqrt(2 / 200), delta=.005)

    def test_uniform_weights_need_a_scale_and_backward_weights_can_be_drawn(self):
        with self.assertRaises(ValueError):
            DenseGLE.initialized(1, 3, 2, initialization="uniform")
        layer = DenseGLE.initialized(1, 3, 2, initialization="uniform", scale=.1, seed=0,
                                     backward_initialization="uniform", activation="relu")
        self.assertTrue(all(abs(weight) <= .1 for weight in layer.weights))
        self.assertEqual(len(layer.backward_weights), 6)
        self.assertEqual(layer.activation, "relu")
        with self.assertRaises(ValueError):
            DenseGLE.initialized(1, 3, 2, initialization="orthogonal")


class WorkflowTests(unittest.TestCase):
    def test_from_widths_builds_each_layer_from_its_seed(self):
        built = MultilayerGLE.from_widths(BATCH, WIDTHS, initialization="he", seed=4, device=DEVICE)
        expected = MultilayerGLE([
            DenseGLE.initialized(BATCH, WIDTHS[0], WIDTHS[1], activation="tanh", initialization="he", seed=4),
            DenseGLE.initialized(BATCH, WIDTHS[1], WIDTHS[2], activation="linear", initialization="he", seed=5),
        ], device=DEVICE)
        self.assertEqual(built.state_dict(), expected.state_dict())
        self.assertEqual(built.device, DEVICE)
        softmax = MultilayerGLE.from_widths(BATCH, (3, 2), output_activation="softmax", eta_scale=.5)
        self.assertEqual((softmax.layers[0].activation, softmax.layers[0].eta_scale), ("softmax", .5))
        with self.assertRaises(ValueError):
            MultilayerGLE.from_widths(BATCH, (3,))

    def test_save_and_load_restore_the_same_network(self):
        original = network()
        original.train(frames(1, WIDTHS[0]), frames(2, WIDTHS[-1]), eta=.05, **SETTINGS)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "network.json"
            original.save(path)
            restored = MultilayerGLE.load(path, device=DEVICE)
            self.assertFalse((Path(directory) / "network.json.partial").exists())
        self.assertEqual(restored.state_dict(), original.state_dict())

    def test_copy_carries_every_part_a_checkpoint_does(self):
        layers = [DenseGLE.initialized(BATCH, WIDTHS[0], WIDTHS[1], activation="elu", tau_m=[.3, .4, .5, .6, .7],
                                       backward_initialization="glorot", eta_scale=.5, seed=40),
                  DenseGLE.initialized(BATCH, WIDTHS[1], WIDTHS[2], activation="softmax", seed=41)]
        original = MultilayerGLE(layers, device=DEVICE)
        original.train(frames(42, WIDTHS[0]), frames(43, WIDTHS[-1]), eta=.05, eta_backward=.01, **SETTINGS)
        self.assertEqual(original.copy().state_dict(), original.state_dict())
        self.assertEqual(original.copy().state_dict(),
                         MultilayerGLE.from_state_dict(original.state_dict(), device=DEVICE).state_dict())
        self.assertEqual(original.with_batch(BATCH).state_dict()["layers"][0]["backward_weights"],
                         original.state_dict()["layers"][0]["backward_weights"])

    def test_copies_are_independent(self):
        original = network()
        duplicate = original.copy()
        before = original.state_dict()
        duplicate.train(frames(3, WIDTHS[0]), frames(4, WIDTHS[-1]), eta=.05, **SETTINGS)
        self.assertEqual(original.state_dict(), before)
        self.assertNotEqual(duplicate.state_dict(), before)

    def test_predict_and_evaluate_leave_the_network_unchanged(self):
        trained = network()
        inputs, targets = frames(5, WIDTHS[0]), frames(6, WIDTHS[-1])
        before = trained.state_dict()
        rates = trained.predict(inputs, **SETTINGS)
        self.assertEqual(rates.shape, (STEPS, BATCH, WIDTHS[-1]))
        loss = trained.evaluate(inputs, targets, **SETTINGS)
        self.assertEqual(trained.state_dict(), before)
        # Evaluation is training with learning off, run on a copy.
        self.assertEqual(loss, trained.copy().train(inputs, targets, eta=0., **SETTINGS))
        # Prediction is the forward pass with no error signals.
        silence = [[[0.] * WIDTHS[-1] for _ in range(BATCH)] for _ in range(STEPS)]
        expected = trained.copy().run(inputs, silence, eta=0., record_layer=-1, **SETTINGS)
        self.assertEqual(rates.tolist(), expected.tolist())

    def test_with_batch_predicts_each_row_as_the_wider_batch_does(self):
        trained = network()
        trained.train(frames(30, WIDTHS[0]), frames(31, WIDTHS[-1]), eta=.05, **SETTINGS)
        inputs = frames(32, WIDTHS[0], 4)
        together = trained.predict(inputs, from_rest=True, **SETTINGS).tolist()
        single = trained.with_batch(1)
        self.assertEqual(single.layers[0].batch, 1)
        self.assertEqual(single.device, DEVICE)
        for row in range(BATCH):
            alone = single.predict([[frame[row]] for frame in inputs], **SETTINGS).tolist()
            self.assertEqual([frame[0] for frame in alone], [frame[row] for frame in together])
        wider = trained.with_batch(3).state_dict()
        self.assertEqual([layer["weights"] for layer in wider["layers"]],
                         [layer["weights"] for layer in trained.state_dict()["layers"]])
        self.assertTrue(all(value == 0. for layer in wider["layers"] for value in layer["rates"]))

    def test_with_time_constants_keeps_the_parameters_and_runs_with_the_constants_given(self):
        trained = network()
        trained.train(frames(30, WIDTHS[0]), frames(31, WIDTHS[-1]), eta=.05, **SETTINGS)
        inputs = frames(32, WIDTHS[0])
        expected = trained.predict(inputs, from_rest=True, **SETTINGS).tolist()
        # Every neuron keeps the constants the calls gave, so other constants in a call change nothing.
        own = trained.with_time_constants(tau_m=[[SETTINGS["tau_m"]] * width for width in WIDTHS[1:]],
                                          tau_r=[[SETTINGS["tau_r"]] * width for width in WIDTHS[1:]])
        self.assertEqual(own.device, DEVICE)
        self.assertEqual([layer["weights"] for layer in own.state_dict()["layers"]],
                         [layer["weights"] for layer in trained.state_dict()["layers"]])
        self.assertIsNone(trained.layers[0].tau_m)
        kept = own.predict(inputs, from_rest=True, dt=SETTINGS["dt"], tau_m=.9, tau_r=.7).tolist()
        for kept_frame, expected_frame in zip(kept, expected):
            for kept_row, expected_row in zip(kept_frame, expected_frame):
                for kept_rate, expected_rate in zip(kept_row, expected_row):
                    self.assertAlmostEqual(kept_rate, expected_rate, places=5)
        # None gives each layer back to the calls' constants.
        called = own.with_time_constants(tau_m=[None, None], tau_r=[None, None])
        self.assertIsNone(called.layers[1].tau_r)
        self.assertEqual(called.predict(inputs, from_rest=True, **SETTINGS).tolist(), expected)
        with self.assertRaisesRegex(ValueError, "one entry per layer"):
            trained.with_time_constants(tau_m=[None])
        with self.assertRaisesRegex(TypeError, "one entry per layer"):
            trained.with_time_constants(tau_m=.4)

    def test_prediction_from_rest_ignores_the_current_traces(self):
        trained = network()
        trained.train(frames(7, WIDTHS[0]), frames(8, WIDTHS[-1]), eta=0., **SETTINGS)
        rested = trained.copy()
        rested.reset_state()
        inputs = frames(9, WIDTHS[0], 3)
        self.assertEqual(trained.predict(inputs, from_rest=True, **SETTINGS).tolist(),
                         rested.predict(inputs, **SETTINGS).tolist())

    def test_fit_matches_chunked_training_and_follows_the_schedule(self):
        inputs, targets = frames(10, WIDTHS[0]), frames(11, WIDTHS[-1])
        fitted, manual = network(), network()
        seen = []
        history = fitted.fit(inputs, targets, epochs=3, eta=.05, chunk_steps=4,
                             schedule=lambda epoch: .05 / (epoch + 1),
                             callback=lambda epoch, loss: seen.append((epoch, loss)), **SETTINGS)
        expected = []
        for epoch in range(3):
            manual.reset_state()
            total = 0.
            for start in range(0, STEPS, 4):
                stop = min(start + 4, STEPS)
                total += manual.train(inputs[start:stop], targets[start:stop], eta=.05 / (epoch + 1),
                                      **SETTINGS) * (stop - start)
            expected.append(total / STEPS)
        self.assertEqual(history, expected)
        self.assertEqual(seen, list(enumerate(history)))
        self.assertEqual(fitted.state_dict(), manual.state_dict())
        self.assertTrue(all(map(isfinite, history)))

    def test_verbose_fit_prints_each_pass(self):
        printed = io.StringIO()
        inputs, targets = frames(33, WIDTHS[0]), frames(34, WIDTHS[-1])
        with contextlib.redirect_stdout(printed):
            history = network().fit(inputs, targets, epochs=2, eta=.05, validation=(inputs, targets), verbose=True,
                                    **SETTINGS)
        lines = printed.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[1], f"epoch 2/2: loss {history[1]:.6g}, validation {history.validation[1]:.6g}, "
                                   f"{history.seconds[1]:.3g} s")
        self.assertEqual(len(history.seconds), 2)
        self.assertTrue(all(seconds > 0 for seconds in history.seconds))

    def test_fit_stops_when_the_callback_says_so(self):
        history = network().fit(frames(12, WIDTHS[0]), frames(13, WIDTHS[-1]), epochs=5, eta=.01,
                                callback=lambda epoch, loss: epoch < 1, **SETTINGS)
        self.assertEqual(len(history), 2)

    def test_fit_learns_a_fixed_mapping(self):
        random = Random(14)
        inputs = [[[random.uniform(-1, 1) for _ in range(WIDTHS[0])] for _ in range(BATCH)] for _ in range(40)]
        targets = [[[.5 * row[0] - .3 * row[1], .2 * row[2]] for row in frame] for frame in inputs]
        history = network(15).fit(inputs, targets, epochs=15, eta=.05, dt=.1, tau_m=.1, tau_r=.1)
        self.assertLess(history[-1], history[0] * .5)

    def test_native_epoch_orders_match_python_across_seed_and_draw_boundaries(self):
        from elisa_learn._workflow import _shuffle_order

        for count in (0, 1, 2, 31, 32, 33, 1025):
            for seed in (0, -7, 2**64 - 1, 2**64, -(2**129 + 13)):
                with self.subTest(count=count, seed=seed):
                    expected = list(range(count))
                    Random(seed).shuffle(expected)
                    self.assertEqual(list(_shuffle_order(count, seed)), expected)

    def test_native_frame_gather_validates_the_entire_chunk_before_writing(self):
        from elisa_learn import _cpu

        source = array("f", range(6))
        output = array("f", [-1]) * 6
        for order in ([1, 0, 3], [1, 0, 2**64 - 1], [0, 1]):
            self.assertFalse(_cpu.reorder_blocks(source, array("Q", order), 2, output))
            self.assertEqual(list(output), [-1] * 6)
        for bounds in ((0, 3, 0), (4, 1, 2), (7, 10, 3), (0, 4, 3)):
            self.assertFalse(_cpu.repeat_frames(source, *bounds, 2, output))
            self.assertEqual(list(output), [-1] * 6)
        self.assertTrue(_cpu.repeat_frames(source, 2, 5, 3, 2, output))
        self.assertEqual(list(output), [0, 1, 2, 3, 2, 3])

    def test_shuffled_chunk_checks_both_destinations_before_writing(self):
        from elisa_learn import _cpu

        inputs = array("f", range(4))
        targets = array("f", range(8))
        frames, wanted = array("f", [-1]) * 4, array("f", [-1]) * 8
        for order, destination in (([1, 2], wanted), ([1, 0], wanted[:-1])):
            self.assertFalse(_cpu.shuffled_chunk(inputs, targets, array("Q", order), 2, 3, 5, 9,
                                                  1, 2, frames, destination))
            self.assertEqual(list(frames), [-1] * 4)
            self.assertEqual(list(destination), [-1] * len(destination))
        self.assertTrue(_cpu.shuffled_chunk(inputs, targets, array("Q", [1, 0]), 2, 3, 5, 9,
                                             1, 2, frames, wanted))
        self.assertEqual(list(frames), [3, 0, 0, 0])
        self.assertEqual(list(wanted), [6, 7, 0, 1, 0, 1, 0, 1])

    def test_shuffled_fit_trains_on_each_pass_held_blocks_in_a_seeded_order(self):
        inputs, targets = frames(16, WIDTHS[0]), frames(17, WIDTHS[-1])
        fitted, manual = network(), network()
        history = fitted.fit(inputs, targets, epochs=2, eta=.05, chunk_steps=3, shuffle=True, hold=2, seed=7,
                             **SETTINGS)
        expected = []
        for epoch in range(2):
            order = list(range(STEPS // 2))
            Random(7 + epoch).shuffle(order)
            shuffled_inputs = [frame for block in order for frame in inputs[2 * block:2 * block + 2]]
            shuffled_targets = [frame for block in order for frame in targets[2 * block:2 * block + 2]]
            manual.reset_state()
            total = 0.
            for start in range(0, STEPS, 3):
                stop = min(start + 3, STEPS)
                total += manual.train(shuffled_inputs[start:stop], shuffled_targets[start:stop], eta=.05,
                                      **SETTINGS) * (stop - start)
            expected.append(total / STEPS)
        self.assertEqual(history, expected)
        self.assertEqual(fitted.state_dict(), manual.state_dict())
        unshuffled = network().fit(inputs, targets, epochs=2, eta=.05, chunk_steps=3, **SETTINGS)
        self.assertNotEqual(history, unshuffled)
        with self.assertRaises(ValueError):
            network().fit(inputs, targets, epochs=1, eta=.05, shuffle=True, hold=3, **SETTINGS)

    def test_fit_stops_after_patience_and_restores_the_best_pass(self):
        trained = network()
        # The validation losses fall to pass 1 and then rise.
        scripted = iter([.5, .2, .3, .4, .1])
        trained.evaluate = lambda inputs, targets, **settings: next(scripted)
        states = []
        history = trained.fit(frames(17, WIDTHS[0]), frames(18, WIDTHS[-1]), epochs=5, eta=.05,
                              validation=(frames(19, WIDTHS[0]), frames(20, WIDTHS[-1])), patience=2,
                              restore_best=True, callback=lambda epoch, loss: states.append(trained.state_dict()),
                              **SETTINGS)
        self.assertEqual(len(history), 4)
        self.assertEqual(history.validation, [.5, .2, .3, .4])
        self.assertEqual(history.best_epoch, 1)
        self.assertEqual(trained.state_dict(), states[1])
        self.assertNotEqual(states[1], states[3])

    def test_a_score_picks_the_best_pass_over_the_validation_loss(self):
        trained = network()
        # The scores peak at pass 2 while the validation losses fall throughout.
        scripted_losses, scripted_scores = iter([.5, .4, .3, .2, .1]), iter([.1, .3, .9, .5, .4])
        trained.evaluate = lambda inputs, targets, **settings: next(scripted_losses)
        seen, states = [], []

        def score(scored):
            seen.append(scored)
            return next(scripted_scores)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.json"
            history = trained.fit(frames(17, WIDTHS[0]), frames(18, WIDTHS[-1]), epochs=5, eta=.05,
                                  validation=(frames(19, WIDTHS[0]), frames(20, WIDTHS[-1])), score=score,
                                  patience=2, restore_best=True, checkpoint=path,
                                  callback=lambda epoch, loss: states.append(trained.state_dict()), **SETTINGS)
            saved = MultilayerGLE.load(path, device=DEVICE).state_dict()
        self.assertEqual(len(history), 5)
        self.assertEqual(history.validation, [.5, .4, .3, .2, .1])
        self.assertEqual(history.scores, [.1, .3, .9, .5, .4])
        self.assertEqual(history.best_epoch, 2)
        self.assertTrue(all(scored is trained for scored in seen))
        self.assertEqual(trained.state_dict(), states[2])
        self.assertEqual(saved, states[2])
        self.assertNotEqual(states[2], states[4])

    def test_min_delta_counts_only_gains_larger_than_it(self):
        trained = network()
        # Each loss falls, but after pass 1 by no more than 0.05 at a time, and pass 4 is 0.06 below pass 1.
        scripted = iter([.5, .3, .26, .25, .24, .23])
        trained.evaluate = lambda inputs, targets, **settings: next(scripted)
        history = trained.fit(frames(17, WIDTHS[0]), frames(18, WIDTHS[-1]), epochs=6, eta=.05,
                              validation=(frames(19, WIDTHS[0]), frames(20, WIDTHS[-1])), patience=3,
                              min_delta=.05, **SETTINGS)
        self.assertEqual(history.validation, [.5, .3, .26, .25, .24, .23])
        self.assertEqual(history.best_epoch, 4)
        for wrong in (-.1, float("nan"), float("inf")):
            with self.subTest(min_delta=wrong), self.assertRaises(ValueError):
                network().fit(frames(17, WIDTHS[0]), frames(18, WIDTHS[-1]), epochs=1, eta=.05,
                              validation=(frames(19, WIDTHS[0]), frames(20, WIDTHS[-1])), min_delta=wrong,
                              **SETTINGS)

    def test_min_delta_runs_out_the_patience_on_small_gains(self):
        trained = network()
        scripted = iter([.5, .48, .47, .46])
        trained.evaluate = lambda inputs, targets, **settings: next(scripted)
        history = trained.fit(frames(17, WIDTHS[0]), frames(18, WIDTHS[-1]), epochs=6, eta=.05,
                              validation=(frames(19, WIDTHS[0]), frames(20, WIDTHS[-1])), patience=2,
                              min_delta=.05, **SETTINGS)
        self.assertEqual(history.validation, [.5, .48, .47])
        self.assertEqual(history.best_epoch, 0)

    def test_a_score_alone_allows_patience_and_shows_in_verbose_lines(self):
        trained = network()
        scripted = iter([.2, .1, .1])
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            history = trained.fit(frames(17, WIDTHS[0]), frames(18, WIDTHS[-1]), epochs=5, eta=.05,
                                  score=lambda scored: next(scripted), patience=2, verbose=True, **SETTINGS)
        self.assertEqual(history.scores, [.2, .1, .1])
        self.assertEqual(history.validation, [])
        self.assertEqual(history.best_epoch, 0)
        self.assertIn(", score 0.2,", printed.getvalue().splitlines()[0])

    def test_warmup_keeps_adaptive_feedback_through_nested_schedules(self):
        inputs, targets = frames(40, WIDTHS[0]), frames(41, WIDTHS[-1])
        trained, manual = network(), network()
        adaptive = reduce_on_plateau(.08, patience=1)
        scheduled = warmup(warmup(adaptive, 2), 4)
        self.assertFalse(hasattr(warmup(lambda epoch: 1.0, 2), "observe"))
        scripted = iter([.2, .3, .4, .5])
        trained.evaluate = lambda *args, **kwargs: next(scripted)
        trained.fit(inputs, targets, epochs=4, eta=1., schedule=scheduled,
                    validation=(inputs, targets), **SETTINGS)
        rates = [.01, .04, .03, .02]
        manual.fit(inputs, targets, epochs=4, eta=1., schedule=rates.__getitem__, **SETTINGS)
        self.assertEqual(trained.state_dict(), manual.state_dict())
        self.assertEqual(adaptive.best, .2)
        self.assertEqual(adaptive.eta, .01)

    def test_fit_lowers_eta_on_a_plateau_and_saves_each_best_pass(self):
        trained, manual = network(), network()
        # The validation loss improves until pass 1, so pass 3 runs at half the rate.
        scripted = iter([.5, .2, .3, .4])
        trained.evaluate = lambda inputs, targets, **settings: next(scripted)
        inputs, targets = frames(40, WIDTHS[0]), frames(41, WIDTHS[-1])
        schedule = reduce_on_plateau(.08, factor=.5, patience=1)
        states = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.json"
            trained.fit(inputs, targets, epochs=4, eta=1., schedule=schedule, checkpoint=path,
                        validation=(frames(42, WIDTHS[0]), frames(43, WIDTHS[-1])),
                        callback=lambda epoch, loss: states.append(trained.state_dict()), **SETTINGS)
            saved = MultilayerGLE.load(path, device=DEVICE).state_dict()
        manual.fit(inputs, targets, epochs=4, eta=1., schedule=[.08, .08, .08, .08 * .5].__getitem__, **SETTINGS)
        self.assertEqual(trained.state_dict(), manual.state_dict())
        self.assertEqual(schedule.eta, .08 * .25)
        self.assertEqual(saved, states[1])
        self.assertNotEqual(states[1], states[3])

    def test_repeat_trains_predicts_and_evaluates_as_the_expanded_frames_do(self):
        random = Random(50)
        samples = [[random.uniform(-1, 1) for _ in range(WIDTHS[0])] for _ in range(6)]
        answers = [[random.uniform(-1, 1) for _ in range(WIDTHS[-1])] for _ in range(6)]
        compact = {"inputs": present(samples, BATCH, 1), "targets": present(answers, BATCH, 1)}
        expanded = {"inputs": present(samples, BATCH, 3), "targets": present(answers, BATCH, 3)}
        compact_network, expanded_network = network(), network()
        # Chunks of four steps split a held sample between two calls.
        compact_history = compact_network.fit(
            **compact, epochs=2, eta=.05, chunk_steps=4, shuffle=True, seed=3, repeat=3,
            validation=(present(samples[:2], BATCH, 1), present(answers[:2], BATCH, 1)), **SETTINGS)
        expanded_history = expanded_network.fit(
            **expanded, epochs=2, eta=.05, chunk_steps=4, shuffle=True, hold=3, seed=3,
            validation=(present(samples[:2], BATCH, 3), present(answers[:2], BATCH, 3)), **SETTINGS)
        self.assertEqual(compact_history, expanded_history)
        self.assertEqual(compact_history.validation, expanded_history.validation)
        self.assertEqual(compact_network.state_dict(), expanded_network.state_dict())
        self.assertEqual(compact_network.predict(compact["inputs"], repeat=3, **SETTINGS).tolist(),
                         expanded_network.predict(expanded["inputs"], **SETTINGS).tolist())
        self.assertEqual(compact_network.evaluate(**compact, repeat=3, **SETTINGS),
                         expanded_network.evaluate(**expanded, **SETTINGS))
        with self.assertRaises(ValueError):
            compact_network.fit(**compact, epochs=1, eta=.05, repeat=0, **SETTINGS)
        with self.assertRaises(ValueError):
            compact_network.evaluate(**compact, repeat=0, **SETTINGS)

    def test_fit_saves_every_pass_without_validation(self):
        trained = network()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.json"
            trained.fit(frames(44, WIDTHS[0]), frames(45, WIDTHS[-1]), epochs=2, eta=.05, checkpoint=path,
                        **SETTINGS)
            self.assertEqual(MultilayerGLE.load(path, device=DEVICE).state_dict(), trained.state_dict())

    def test_fit_reports_validation_from_rest_and_needs_it_for_patience(self):
        trained, reference = network(), network()
        validation = (frames(21, WIDTHS[0]), frames(22, WIDTHS[-1]))
        history = trained.fit(frames(23, WIDTHS[0]), frames(24, WIDTHS[-1]), epochs=1, eta=.05,
                              validation=validation, **SETTINGS)
        reference.fit(frames(23, WIDTHS[0]), frames(24, WIDTHS[-1]), epochs=1, eta=.05, **SETTINGS)
        self.assertEqual(history.validation, [reference.evaluate(*validation, from_rest=True, **SETTINGS)])
        self.assertEqual(history.best_epoch, 0)
        self.assertEqual(history.scores, [])
        for wrong in (dict(patience=2), dict(restore_best=True)):
            with self.assertRaises(ValueError):
                network().fit(frames(23, WIDTHS[0]), frames(24, WIDTHS[-1]), epochs=1, eta=.05, **wrong, **SETTINGS)

    def test_load_state_dict_takes_a_checkpoint_of_the_same_shape(self):
        source, target = network(25), network(26)
        source.train(frames(27, WIDTHS[0]), frames(28, WIDTHS[-1]), eta=.05, **SETTINGS)
        target.load_state_dict(source.state_dict())
        self.assertEqual(target.state_dict(), source.state_dict())
        self.assertEqual(target.device, DEVICE)
        other = MultilayerGLE([DenseGLE.initialized(BATCH, WIDTHS[0], WIDTHS[-1], seed=0)], device=DEVICE)
        with self.assertRaises(ValueError):
            target.load_state_dict(other.state_dict())

    def test_summary_counts_each_layers_parameters(self):
        lines = network().summary().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[1].split() == ["0", "3", "5", "tanh", "20"])
        self.assertTrue(lines[-1].split() == ["total", str(3 * 5 + 5 + 5 * 2 + 2)])


class ScheduleTests(unittest.TestCase):
    def test_schedules_give_each_pass_its_rate(self):
        self.assertEqual([step_decay(1., .5, 2)(epoch) for epoch in range(5)], [1., 1., .5, .5, .25])
        self.assertEqual([exponential_decay(2., .5)(epoch) for epoch in range(3)], [2., 1., .5])
        cosine = cosine_decay(1., 4, floor=.2)
        self.assertEqual(cosine(0), 1.)
        self.assertAlmostEqual(cosine(2), .6)
        self.assertEqual([cosine(4), cosine(9)], [.2, .2])
        self.assertEqual([warmup(lambda epoch: 3., 3)(epoch) for epoch in range(4)], [1., 2., 3., 3.])
        for wrong in (lambda: step_decay(1., .5, 0), lambda: cosine_decay(1., 0), lambda: warmup(lambda e: 1., 0)):
            with self.assertRaises(ValueError):
                wrong()

    def test_linear_decay_and_cosine_restarts_follow_their_cycles(self):
        decay = linear_decay(1., 4, floor=.2)
        self.assertEqual([decay(0), decay(4), decay(7)], [1., .2, .2])
        self.assertAlmostEqual(decay(2), .6)
        restarts = cosine_restarts(1., 2, growth=2)
        # Cycles of 2, 4 and 8 passes start at passes 0, 2 and 6.
        self.assertEqual([restarts(epoch) for epoch in (0, 2, 6)], [1., 1., 1.])
        self.assertAlmostEqual(restarts(1), .5)
        self.assertAlmostEqual(restarts(4), .5)
        self.assertAlmostEqual(restarts(10), .5)
        same = cosine_restarts(1., 3)
        self.assertEqual([same(epoch) for epoch in range(3)], [same(epoch + 3) for epoch in range(3)])
        for wrong in (lambda: linear_decay(1., 0), lambda: cosine_restarts(1., 0),
                      lambda: cosine_restarts(1., 2, growth=0)):
            with self.assertRaises(ValueError):
                wrong()

    def test_a_copied_plateau_schedule_goes_its_own_way(self):
        schedule = reduce_on_plateau(1., patience=1)
        self.assertIsNone(schedule.best)
        schedule.observe(.5)
        for copied in (copy.deepcopy(schedule), pickle.loads(pickle.dumps(schedule))):
            copied.observe(.6)
            self.assertEqual((copied.eta, copied.best), (.5, .5))
        self.assertEqual((schedule.eta, schedule.waited), (1., 0))

    def test_plateau_requires_a_finite_improvement_threshold(self):
        for delta in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "min_delta"):
                reduce_on_plateau(1.0, min_delta=delta)

    def test_reduce_on_plateau_waits_for_patience_and_keeps_the_floor(self):
        schedule = reduce_on_plateau(1., factor=.5, patience=2, floor=.3, min_delta=.01)
        rates = []
        for loss in (1., .995, .99, .5, .6, .7, .8, .9, 1.):
            rates.append(schedule(len(rates)))
            schedule.observe(loss)
        self.assertEqual(rates, [1., 1., 1., .5, .5, .5, .3, .3, .3])
        self.assertEqual(schedule.best, .5)
        for wrong in (dict(factor=1.), dict(factor=0.), dict(patience=0), dict(floor=-1.), dict(min_delta=-.1)):
            with self.assertRaises(ValueError):
                reduce_on_plateau(1., **wrong)


if __name__ == "__main__":
    unittest.main()

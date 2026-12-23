"""The GPU hosts refuse host memory that does not fit a copy and report why a trainer could not be created, and
Metal trainers share the compiled kernels safely."""

from __future__ import annotations

from array import array
from ctypes import CDLL, c_char_p, c_float, c_size_t, c_uint, c_void_p, create_string_buffer
from typing import TYPE_CHECKING, Any
import unittest

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, HOST, NOT_BUILT
from elisa_learn import MultilayerGLE
from elisa_learn._gpu_training import _native

if TYPE_CHECKING:
    from collections.abc import Callable

# A first value so near the end of 32 bits that adding a few values to it wraps.
NEAR_THE_END = 2**32 - 2
# What fills the caller's memory before a call, and how many bytes past a message's room a host must leave as they are.
FILL, GUARD = b"\xff", 4
# A program without the kernels a trainer needs. ROCm loads machine code, which nobody writes by hand.
UNRELATED = {"metal": b"kernel void unrelated() {}",
             "cuda": b".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry unrelated() { ret; }\n"}
# What the backend's own compiler says of a text that is no program.
NO_PROGRAM = {"metal": "error", "cuda": "invalid"}


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class HostCopies(unittest.TestCase):
    """Every copy between the host and the device is checked against the length the host's view carries, so one
    that does not fit is refused with a message rather than run past either buffer."""

    def setUp(self) -> None:
        self.gpu = MultilayerGLE.from_widths(2, (3, 4, 2), seed=0, device=BLOCK_DEVICE)._gpu

    def assert_refused(self, entry: Callable[..., Any], values: array[float], first: int | None, words: str) -> None:
        with self.assertRaisesRegex(RuntimeError, words):
            self.gpu._copy(entry, values, first)

    def test_a_write_past_the_model_state_is_refused(self) -> None:
        library, count = self.gpu._library, self.gpu._count
        self.assert_refused(library.elisa_gpu_write, array("f", [0.]) * 2, count - 1, "fewer values than given")
        self.assert_refused(library.elisa_gpu_write, array("f", [0.]) * 4, NEAR_THE_END, "fewer values than given")

    def test_a_read_needs_room_for_the_whole_model_state(self) -> None:
        library, count = self.gpu._library, self.gpu._count
        self.assert_refused(library.elisa_gpu_read, array("f", [0.]) * (count - 1), None, "whole model state")
        self.assert_refused(library.elisa_gpu_read, array("f", [0.]) * (count + 1), None, "whole model state")

    def test_a_copy_past_the_block_buffer_is_refused(self) -> None:
        library = self.gpu._library
        self.assert_refused(library.elisa_gpu_read_blocks, array("f", [0.]) * 4, NEAR_THE_END, "fewer values")
        self.assert_refused(library.elisa_gpu_write_blocks, array("f", [0.]) * 4, NEAR_THE_END, "fewer values")

    def test_zeroing_refuses_a_run_outside_the_model_state(self) -> None:
        for ranges in ((self.gpu._count, 1), (0, self.gpu._count + 1), (NEAR_THE_END, 4), (0,)):
            with self.subTest(ranges=ranges):
                values, message = (c_uint * len(ranges))(*ranges), create_string_buffer(1024)
                self.assertFalse(self.gpu._library.elisa_gpu_zero(self.gpu._handle, _native._address(values),
                                                                  len(values), message, len(message)))
                self.assertIn("ranges to zero", message.value.decode(errors="replace"))

    def test_a_message_stays_inside_the_room_given(self) -> None:
        """A failure's message is cut to the room the caller gives it and ends in a zero byte there; no room leaves
        the caller's memory untouched. Guard bytes past the room show that nothing is written beyond it."""
        library, values = self.gpu._library, (c_uint * 1)(0)
        whole = create_string_buffer(1024)
        self.assertFalse(library.elisa_gpu_zero(self.gpu._handle, _native._address(values), len(values), whole,
                                                len(whole)))
        for room in (0, 1, 8):
            with self.subTest(room=room):
                message = create_string_buffer(FILL * (room + GUARD), room + GUARD)
                self.assertFalse(library.elisa_gpu_zero(self.gpu._handle, _native._address(values), len(values),
                                                        message, room))
                written = whole.value[:room - 1] + b"\0" if room else b""
                self.assertEqual(message.raw, written + FILL * (room + GUARD - len(written)))

    def test_copies_that_fit_still_run(self) -> None:
        state = self.gpu.raw_state()
        self.gpu.set_raw_state(state)
        self.gpu.reset()
        self.assertEqual(len(self.gpu.raw_state()), self.gpu._count)

    def test_frames_are_kept_on_the_device(self) -> None:
        """Every GPU host keeps values in device memory of their own, for chunks and examples to read there."""
        self.assertTrue(self.gpu.keeps_frames())
        kept = self.gpu.keep_frames(array("f", [1., 2., 3.]))
        self.assertIsNotNone(kept.address)
        self.assertEqual(len(kept), 3)

    @unittest.skipUnless(BLOCK_DEVICE == "metal", "only the Metal host knows how many values a kept copy holds")
    def test_a_kept_copy_shorter_than_its_chunk_is_refused(self) -> None:
        """Frames a value short, and signals a value short. A refused chunk leaves its trainer failed, so each
        takes a trainer of its own."""
        batch, steps, inputs, outputs = 2, 4, 3, 2
        alignment = dict(deviation=0.0, rate=0.0, decay=0.0, seed=0, first_step=0)
        for frames_short, signals_short in ((1, 0), (0, 1)):
            with self.subTest(frames_short=frames_short, signals_short=signals_short):
                gpu = MultilayerGLE.from_widths(batch, (inputs, 4, outputs), seed=0, device=BLOCK_DEVICE)._gpu
                frames = gpu.keep_frames(array("f", [0.]) * (steps * batch * inputs - frames_short))
                signals = gpu.keep_frames(array("f", [0.]) * (steps * batch * outputs - signals_short))
                with self.assertRaisesRegex(RuntimeError, "kept copy holds fewer values"):
                    gpu.run(frames, signals, array("f"), 2, batch, steps, True, (.1, .4, .3, .01, 0., 1.), alignment)


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class HostFailures(unittest.TestCase):
    def create(self, source: bytes, values: tuple[float, ...] = (0., 0., 0., 0.)) -> tuple[None, str]:
        host = CDLL(str(HOST))
        host.elisa_gpu_create.argtypes = [c_char_p, c_void_p, c_size_t, c_void_p, c_size_t]
        host.elisa_gpu_create.restype = c_void_p
        message, initial = create_string_buffer(1024), (c_float * len(values))(*values)
        handle = host.elisa_gpu_create(source, _native._address(initial), len(initial), message, len(message))
        return handle, message.value.decode(errors="replace")

    def test_source_that_does_not_compile_reports_the_compiler(self) -> None:
        handle, message = self.create(b"this is no program")
        self.assertIsNone(handle)
        self.assertTrue(message)
        self.assertIn(NO_PROGRAM.get(BLOCK_DEVICE, ""), message)

    @unittest.skipUnless(BLOCK_DEVICE in UNRELATED, f"{BLOCK_DEVICE} loads machine code")
    def test_source_without_the_kernels_is_refused(self) -> None:
        handle, message = self.create(UNRELATED[BLOCK_DEVICE])
        self.assertIsNone(handle)
        self.assertTrue(message)

    def test_an_empty_model_state_is_refused(self) -> None:
        handle, message = self.create(_native._kernel_source(BLOCK_DEVICE, HOST), ())
        self.assertIsNone(handle)
        self.assertIn("at least one value", message)

    @unittest.skipUnless(BLOCK_DEVICE == "metal", "only Metal compiles kernels for several trainers at once")
    def test_kernels_that_do_not_compile_report_the_compiler(self) -> None:
        host = CDLL(str(HOST))
        host.elisa_gpu_compile.argtypes = [c_char_p, c_void_p, c_size_t]
        host.elisa_gpu_compile.restype = c_void_p
        message = create_string_buffer(1024)
        self.assertIsNone(host.elisa_gpu_compile(b"this is no program", message, len(message)))
        self.assertIn("error", message.value.decode(errors="replace"))


SETTINGS: dict[str, Any] = dict(dt=.1, tau_m=.4, tau_r=.3, eta=.05)
INPUTS = [[[.5, -.25, 1.]] * 2] * 3
TARGETS = [[[.25, -.5]] * 2] * 3


@unittest.skipUnless(BLOCK_DEVICE == "metal" and BLOCKS_BUILT, "only Metal trainers share compiled kernels; build them with `make metal`")
class SharedKernels(unittest.TestCase):
    def test_every_trainer_of_the_process_shares_one_compiled_set(self) -> None:
        first = MultilayerGLE.from_widths(2, (3, 4, 2), device="metal")
        _, _, compiled = _native._backend("metal")
        self.assertIsNotNone(compiled)
        first.copy()
        self.assertIs(_native._backend("metal")[2], compiled)

    def test_a_trainer_outlives_the_compiled_set_it_was_made_from(self) -> None:
        native, library, shared = _native._backend("metal")
        message = create_string_buffer(1024)
        own = native.elisa_gpu_compile(_native._kernel_source("metal", library), message, len(message))
        self.assertTrue(own, message.value)
        _native._BACKENDS["metal"] = (native, library, own)
        try:
            kept = MultilayerGLE.from_widths(2, (3, 4, 2), device="metal")
        finally:
            _native._BACKENDS["metal"] = (native, library, shared)
        # The trainer holds its own references, so it trains on after the set is released.
        native.elisa_gpu_release_compiled(own)
        reference = MultilayerGLE.from_widths(2, (3, 4, 2), device="metal")
        self.assertEqual(kept.train(INPUTS, TARGETS, **SETTINGS), reference.train(INPUTS, TARGETS, **SETTINGS))
        self.assertEqual(kept.state_dict(), reference.state_dict())


if __name__ == "__main__":
    unittest.main()

"""Ctrl-C at the worst moment: while the library works, right before it asks Python something."""

from __future__ import annotations

from ctypes import CDLL, Structure, cast
from signal import SIGINT
import unittest

try:
    # Sends this thread the signal that its argument says, and answers 0.
    _RAISE = CDLL(None)["raise"]
except (AttributeError, OSError, TypeError):
    _RAISE = None

needs_signals = unittest.skipIf(_RAISE is None, "the C library cannot be asked to send a signal")


def interrupt_in(callbacks: Structure, name: str) -> None:
    """Have the callback `name` send Ctrl-C from C in place of answering, so that Python learns of it in the next one."""
    callbacks.context = SIGINT
    setattr(callbacks, name, cast(_RAISE, dict(callbacks._fields_)[name]))

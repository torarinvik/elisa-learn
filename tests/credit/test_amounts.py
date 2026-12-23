"""Column transfers must validate the whole layout before writing any row."""

from __future__ import annotations

import unittest
from array import array
from sys import maxsize

from elisa_learn import _cpu


class ColumnTransfers(unittest.TestCase):
    def test_last_columns_across_rows(self) -> None:
        narrow = array("f", [1, 2, 3, 4])
        wide = array("f", [9] * 6)
        self.assertTrue(_cpu.put_columns(narrow, 2, wide, 3, 1))
        self.assertEqual(list(wide), [9, 1, 2, 9, 3, 4])
        self.assertTrue(_cpu.add_columns(narrow, 2, wide, 3, 1))
        self.assertEqual(list(wide), [9, 2, 4, 9, 6, 8])
        self.assertTrue(_cpu.take_columns(wide, 3, 1, narrow, 2))
        self.assertEqual(list(narrow), [2, 4, 6, 8])

    def test_reject_invalid_layout_before_writing(self) -> None:
        for width, stride, first in (
            (0, 3, 0),
            (2, 0, 0),
            (4, 3, 0),
            (2, 3, 2),
            (3, 3, 0),
            (2, 4, 0),
            (1, 3, 0),
            (2, 3, 2 * maxsize + 1),
            (2, maxsize + 4, 0),  # Two rows would wrap to six elements.
        ):
            with self.subTest(width=width, stride=stride, first=first):
                narrow = array("f", [1, 2, 3, 4])
                wide = array("f", [9] * 6)
                self.assertFalse(_cpu.put_columns(narrow, width, wide, stride, first))
                self.assertFalse(_cpu.add_columns(narrow, width, wide, stride, first))
                self.assertFalse(_cpu.take_columns(wide, stride, first, narrow, width))
                self.assertEqual(list(narrow), [1, 2, 3, 4])
                self.assertEqual(list(wide), [9] * 6)

    def test_empty_rows_still_require_valid_offsets(self) -> None:
        source = array("f")
        target = array("f")
        self.assertTrue(_cpu.put_columns(source, 1, target, 2, 1))
        self.assertFalse(_cpu.put_columns(source, 1, target, 2, 2 * maxsize + 1))

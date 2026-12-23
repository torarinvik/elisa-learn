"""Reading samples and labels from CSV files, and numbering labels by class."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest

from elisa_learn import encode_labels, one_hot, read_csv


def written(directory: str, text: str, name: str = "data.csv") -> Path:
    path = Path(directory) / name
    path.write_text(text)
    return path


class ReadCsvTests(unittest.TestCase):
    def test_reads_features_and_the_last_column_as_text_labels(self) -> None:
        with TemporaryDirectory() as directory:
            samples, labels = read_csv(written(directory, "5.1,3.5,setosa\n6.2, 2.9 ,versicolor\n\n7.0,3.2,setosa\n"))
        self.assertEqual(samples, [[5.1, 3.5], [6.2, 2.9], [7.0, 3.2]])
        self.assertEqual(labels, ["setosa", "versicolor", "setosa"])

    def test_skips_a_header_and_converts_labels_from_any_column(self) -> None:
        with TemporaryDirectory() as directory:
            path = written(directory, "label;x;y\n1;0.5;-1\n0;2;3e-1\n")
            samples, labels = read_csv(path, label_column=0, label_type=int, header=True, delimiter=";")
        self.assertEqual(samples, [[0.5, -1.0], [2.0, 0.3]])
        self.assertEqual(labels, [1, 0])

    def test_reads_every_column_as_a_feature_without_a_label_column(self) -> None:
        with TemporaryDirectory() as directory:
            self.assertEqual(read_csv(written(directory, "1,2\n3,4\n"), label_column=None),
                             ([[1.0, 2.0], [3.0, 4.0]], None))
            self.assertEqual(read_csv(written(directory, "x,y\n", "empty.csv"), header=True), ([], []))

    def test_float_labels_become_regression_targets(self) -> None:
        with TemporaryDirectory() as directory:
            samples, values = read_csv(written(directory, "1,2,0.25\n3,4,-1.5\n"), label_type=float)
        self.assertEqual([[value] for value in values], [[0.25], [-1.5]])
        self.assertEqual(samples, [[1.0, 2.0], [3.0, 4.0]])

    def test_reads_fields_as_the_csv_module_and_float_do(self) -> None:
        fields = ("1", "+3e4", ".5", "5.", "1e400", "-1e-400", "-INF", "infinity", "10_000", " 7 ", "9\u3000", "\u00a08",
                  "0.1000000000000000055511151231257827", "4.9e-324", "1.7976931348623159e308")
        texts = ('"a,1"', '"x ""y"" z"', '"two\nlines"', 'mid"quote', '"open"tail', " cat ", "\u00e6", "")
        rows = [f"{number},{texts[place % len(texts)]}" for place, number in enumerate(fields)]
        with TemporaryDirectory() as directory:
            path = written(directory, "\r\n".join(rows))
            with open(path, newline="", encoding="utf-8") as file:
                expected = [[float(number), text.strip()] for number, text in csv.reader(file)]
            samples, labels = read_csv(path)
            self.assertEqual([[*sample, label] for sample, label in zip(samples, labels)], expected)
            for wrong in ("1__0", "_1", "0x10", "1e", "--1", "1 2", ""):
                with self.assertRaisesRegex(ValueError, "line 1: could not convert string to float"):
                    read_csv(written(directory, f"{wrong},a\n"))

    def test_the_delimiter_is_one_plain_character(self) -> None:
        for delimiter, error in (("", TypeError), (";;", TypeError), (None, TypeError), ('"', ValueError), ("\n", ValueError),
                                 ("\u00a7", ValueError)):
            with self.assertRaisesRegex(error, "one (ASCII )?character"):
                read_csv("unread.csv", delimiter=delimiter)

    def test_says_where_a_file_is_not_utf_8(self) -> None:
        with TemporaryDirectory() as directory:
            path = written(directory, "")
            for text, header in ((b"1,\xe9,a\n", False), (b"1,2,\xe9\n", False), (b"\xe9,x,y\n1,2,a\n", True)):
                with open(path, "wb") as file:
                    file.write(text)
                with self.assertRaises(UnicodeDecodeError) as raised:
                    read_csv(path, header=header)
                self.assertEqual(raised.exception.start, text.index(b"\xe9"))

    def test_names_the_line_of_a_bad_row(self) -> None:
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "line 2: expected 3 columns, received 2"):
                read_csv(written(directory, "1,2,a\n3,b\n"))
            with self.assertRaisesRegex(ValueError, "line 3: could not convert"):
                read_csv(written(directory, "1,2,a\n\n3,x,b\n"))
            with self.assertRaisesRegex(ValueError, "line 1: label 'a'"):
                read_csv(written(directory, "1,2,a\n"), label_type=int)
            with self.assertRaisesRegex(ValueError, "label_column 3 is outside rows of 3 columns"):
                read_csv(written(directory, "1,2,a\n"), label_column=3)
            with self.assertRaisesRegex(ValueError, "a feature column besides"):
                read_csv(written(directory, "a\nb\n"))


class EncodeLabelsTests(unittest.TestCase):
    def test_numbers_labels_by_their_sorted_classes(self) -> None:
        codes, classes = encode_labels(["versicolor", "setosa", "virginica", "setosa"])
        self.assertEqual(classes, ["setosa", "versicolor", "virginica"])
        self.assertEqual(codes, [1, 0, 2, 0])
        self.assertEqual(one_hot(codes, len(classes))[0], [0.0, 1.0, 0.0])

    def test_numbers_another_set_with_the_training_classes(self) -> None:
        _, classes = encode_labels(["b", "a", "c"])
        self.assertEqual(encode_labels(["c", "c"], classes), ([2, 2], ["a", "b", "c"]))
        with self.assertRaisesRegex(ValueError, "label 'd' is not among the classes"):
            encode_labels(["a", "d"], classes)
        with self.assertRaisesRegex(ValueError, "classes must not repeat"):
            encode_labels(["a"], ["a", "a"])


if __name__ == "__main__":
    unittest.main()

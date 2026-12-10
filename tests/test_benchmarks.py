import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from opd_tfm.benchmarks import BENCHMARKS, MOVIE_INPUTS, read_boston, read_druglib, read_movies
from opd_tfm.data import benchmark_splits, feature_key


class BenchmarkTests(unittest.TestCase):
    def test_boston_omits_but_does_not_shift_the_racial_variable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boston.txt"
            path.write_text("MEDV Median value\n" + ("1 2 3 4 5 6 7 8 9 10 11\n999 12 42\n" * 506))
            rows, official_test = read_boston(path)
            self.assertEqual(len(rows), 506)
            self.assertIsNone(official_test)
            self.assertEqual(rows[0], ("0001", (*map(str, range(1, 13)), "42")))
            self.assertNotIn("b", BENCHMARKS["boston-housing"].columns)

    def test_movie_reader_keeps_first_title_year_and_omits_short_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "movies.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("title", *MOVIE_INPUTS, "Short", "length"))
                values = (1999, "7.5", 20, 1, 0, 1, 0, 0, 0)
                writer.writerow(("Example", *values, 0, 110))
                writer.writerow((" example ", *values, 1, 111))
                writer.writerow(("Example", 2000, *values[1:], 0, 112))
            rows, _ = read_movies(path)
            self.assertEqual([row_id for row_id, _ in rows], ["00001", "00003"])
            self.assertEqual(rows[0][1], tuple(map(str, (*values, 110))))

    def test_druglib_ordinal_mapping_and_partition_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "druglib.zip"
            header = "rating\teffectiveness\tsideEffects\tbenefitsReview\tsideEffectsReview\n"
            with ZipFile(path, "w") as source:
                source.writestr("drugLibTrain_raw.tsv", header + "8\tHighly Effective\tNo Side Effects\thelp with sleep\tnone\n")
                source.writestr("drugLibTest_raw.tsv", header + "2\tIneffective\tSevere Side Effects\tno benefit\tfoot pain\n")
            train, test = read_druglib(path)
            self.assertEqual(train, [("train:0001", (5, 1, 3, 1, "8"))])
            self.assertEqual(test, [("test:0001", (1, 4, 2, 2, "2"))])

        train = [{"row_id": f"train:{i}", "features": [str(i)]} for i in range(681)]
        test = [{"row_id": f"test:{i}", "features": [str(i)]} for i in range(680, 1030)]
        split = benchmark_splits("druglib-satisfaction", train, test, 42)
        development = [row for name in ("train_pool", "adapt", "val") for row in split[name]]
        held_out = split["test_pool"] + split["test"]
        self.assertEqual(len(development), 680)
        self.assertEqual(len(held_out), 350)
        self.assertTrue(all(row["row_id"].startswith("train:") for row in development))
        self.assertTrue(all(row["row_id"].startswith("test:") for row in held_out))
        self.assertTrue(set(map(feature_key, development)).isdisjoint(map(feature_key, held_out)))

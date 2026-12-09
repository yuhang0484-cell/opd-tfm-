import tempfile
import unittest
from pathlib import Path

from opd_tfm.artifacts import read_json, read_rows
from opd_tfm.data import load_prepared, prepare, split_rows
from opd_tfm.prompt import render_prompt
from opd_tfm.teacher import build_cache, match_cache


class DataTests(unittest.TestCase):
    def test_duplicate_features_with_different_decimal_spellings_stay_together(self):
        rows = [{"features": ["5.00", "-0.0"], "row_id": "a"},
                {"features": ["5", "0"], "row_id": "b"}]
        self.assertIn(rows, list(split_rows(rows, 42).values()) + list(split_rows(rows[::-1], 42).values()))

    def test_prepare_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared, teacher = Path(tmp) / "data", Path(tmp) / "teacher"
            prepare(prepared, None, 42, 43, 44)
            manifest, full, queries = load_prepared(prepared, "full")
            _, smaller, _ = load_prepared(prepared, "64")
            self.assertEqual(full["examples"][:64], smaller["examples"])
            self.assertEqual(manifest["counts"], {"pool": 128, "adapt": 512, "val": 128, "test": 262})
            self.assertFalse((prepared / "truth/adapt.jsonl").exists())
            self.assertEqual(set(queries["adapt"][0]), {"row_id", "features"})
            prompt = render_prompt(smaller, queries["adapt"][0])[0]["content"]
            self.assertEqual(prompt.count(" -> "), 64)
            build_cache(prepared, "64", teacher, None, "cpu", 45)
            _, preds = match_cache(prepared, smaller, queries, teacher)
            self.assertEqual(len(preds), 902)
            self.assertNotIn("true_target", next(iter(preds.values())))
            with self.assertRaisesRegex(ValueError, "context"):
                match_cache(prepared, full, queries, teacher)
            with (teacher / "predictions.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                match_cache(prepared, smaller, queries, teacher)

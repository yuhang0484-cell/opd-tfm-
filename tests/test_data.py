import tempfile
import unittest
from pathlib import Path

from opd_tfm.artifacts import read_rows
from opd_tfm.data import load_prepared, prepare, split_rows
from opd_tfm.prompt import render_prompt
from opd_tfm.teacher import build_cache, match_cache


class DataTests(unittest.TestCase):
    def test_duplicate_features_with_different_decimal_spellings_stay_together(self):
        rows = [{"features": ["5.00", "-0.0"], "row_id": "a"},
                {"features": ["5", "0"], "row_id": "b"}]
        actual = [sorted(row["row_id"] for row in part) for part in split_rows(rows, 42).values()]
        self.assertIn(["a", "b"], actual)

    def test_prepare_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared, teacher = Path(tmp) / "data", Path(tmp) / "teacher"
            prepare(prepared, None, 42, 43, 44, rounds=18)
            mirrored = Path(tmp) / "same-plan"
            prepare(mirrored, None, 42, 43, 44, rounds=18)
            data = load_prepared(prepared)
            self.assertEqual(data.schedule, load_prepared(mirrored).schedule)
            expanded = Path(tmp) / "larger-contexts"
            prepare(expanded, None, 42, 43, 44, rounds=18, context_size=128)
            larger = load_prepared(expanded)
            for (small_id, small_queries), (large_id, large_queries) in zip(data.rounds, larger.rounds, strict=True):
                self.assertEqual(small_queries, large_queries)
                self.assertEqual(data.contexts[small_id]["examples"], larger.contexts[large_id]["examples"][:100])
            self.assertEqual(data.manifest["counts"], {
                "train_pool": 300, "adapt": 280, "val": 100, "test_pool": 200, "test": 150,
            })
            self.assertEqual(data.tier, "100")
            self.assertFalse((prepared / "truth/adapt.jsonl").exists())
            self.assertEqual(set(data.queries["adapt"][0]), {"row_id", "features"})
            pools = {name: {row["row_id"] for row in read_rows(prepared / f"context/{name}.jsonl")}
                     for name in ("train_pool", "test_pool")}
            sets = [*pools.values(), *({row["row_id"] for row in rows} for rows in data.queries.values())]
            self.assertEqual(len(set.union(*sets)), sum(map(len, sets)))
            for split, pool in (("adapt", "train_pool"), ("val", "train_pool"), ("test", "test_pool")):
                for context, _, _ in data.examples(split):
                    ids = {row["row_id"] for row in context["examples"]}
                    self.assertEqual(len(ids), 100)
                    self.assertLessEqual(ids, pools[pool])
            visits = list(data.examples("adapt"))
            self.assertEqual(len(visits), 18 * 16)
            self.assertEqual(len({row["row_id"] for _, row, _ in visits}), 280)
            for start in range(0, len(visits), 16):
                batch = visits[start:start + 16]
                self.assertEqual(len({ctx["context_id"] for ctx, _, _ in batch}), 1)
                self.assertEqual(len({row["row_id"] for _, row, _ in batch}), 16)
            self.assertNotEqual(data.rounds[0][0], data.rounds[1][0])
            prompt = render_prompt(visits[0][0], visits[0][1], "synthetic")[0]["content"]
            self.assertEqual(prompt.count(" -> "), 100)
            build_cache(prepared, None, teacher, None, "cpu", 45)
            _, preds = match_cache(prepared, data, teacher)
            self.assertEqual(len(preds), 18 * 16 + 100 + 150)
            self.assertNotIn("true_target", next(iter(preds.values())))
            self.assertEqual({context for (context, _), row in preds.items() if row["split"] == "test"},
                             {data.evaluation["test"]})
            other = Path(tmp) / "different-plan"
            prepare(other, None, 42, 99, 44, rounds=18)
            with self.assertRaisesRegex(ValueError, "context schedule"):
                match_cache(other, load_prepared(other), teacher)
            with (teacher / "predictions.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                match_cache(prepared, data, teacher)

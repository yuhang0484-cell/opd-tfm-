import tempfile
import unittest
from pathlib import Path

from opd_tfm.artifacts import file_hash, read_json, read_rows, write_json
from opd_tfm.data import load_prepared, prepare, split_rows
from opd_tfm.prompt import render_prompt
from opd_tfm.teacher import build_cache, load_cache, match_cache


class DataTests(unittest.TestCase):
    def test_kumo_cache_requires_rebuilding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "manifest.json", {"teacher": {"kind": "nvidia-kumo-tabular", "statistic": "q500"}})
            with self.assertRaisesRegex(ValueError, "requires TabPFN V2 predictive means"):
                load_cache(root)

    def test_mixed_plan_is_rejected_before_loading_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "manifest.json", {"version": "mixed-regression-v1", "dataset": "mixed"})
            with self.assertRaisesRegex(ValueError, "Expected single-dataset prepared data"):
                load_prepared(root)

    def test_duplicate_features_with_different_decimal_spellings_stay_together(self):
        rows = [{"features": ["5.00", "-0.0"], "row_id": "a"},
                {"features": ["5", "0"], "row_id": "b"}]
        actual = [sorted(row["row_id"] for row in part) for part in split_rows(rows, 42).values()]
        self.assertIn(["a", "b"], actual)

    def test_default_50_round_plan_preserves_original_25_round_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root / "original", None, 42, 43, 44, rounds=25)
            prepare(root / "extended", None, 42, 43, 44)
            original = load_prepared(root / "original")
            extended = load_prepared(root / "extended")
            self.assertEqual(len(extended.rounds), 50)
            self.assertEqual(extended.rounds[:25], original.rounds)
            self.assertEqual(extended.evaluation, original.evaluation)
            self.assertEqual(extended.queries, original.queries)
            self.assertEqual(sum(len(queries) for _, queries in extended.rounds), 800)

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
                small, large = data.contexts[small_id]["examples"], larger.contexts[large_id]["examples"]
                common = min(len(small), len(large))
                self.assertEqual(small[:common], large[:common])
            self.assertEqual(data.manifest["counts"], {
                "train_pool": 300, "adapt": 280, "val": 100, "test_pool": 200, "test": 150,
            })
            self.assertEqual(data.tier, "100")
            self.assertEqual(data.schedule["train_context_range"], [50, 150])
            self.assertEqual(data.schedule["evaluation_context_size"], 100)
            self.assertFalse((prepared / "truth/adapt.jsonl").exists())
            self.assertEqual(set(data.queries["adapt"][0]), {"row_id", "features"})
            pools = {name: {row["row_id"] for row in read_rows(prepared / f"context/{name}.jsonl")}
                     for name in ("train_pool", "test_pool")}
            sets = [*pools.values(), *({row["row_id"] for row in rows} for rows in data.queries.values())]
            self.assertEqual(len(set.union(*sets)), sum(map(len, sets)))
            for split, pool in (("adapt", "train_pool"), ("val", "train_pool"), ("test", "test_pool")):
                for context, _, _ in data.examples(split):
                    ids = {row["row_id"] for row in context["examples"]}
                    if split == "adapt":
                        self.assertTrue(50 <= len(ids) <= 150)
                    else:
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
            self.assertGreater(len({len(data.contexts[key]["examples"]) for key, _ in data.rounds}), 1)
            prompt = render_prompt(visits[0][0], visits[0][1], "synthetic")[0]["content"]
            self.assertEqual(prompt.count(" -> "), len(visits[0][0]["examples"]))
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

    def test_boston_draws_both_endpoints_with_an_independent_evaluation_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "boston.txt"
            source.write_text("MEDV Median value\n" + "".join(
                f"{i} 2 3 4 5 6 7 8 9 10 11\n999 12 42\n" for i in range(506)
            ))
            prepared = root / "prepared"
            prepare(prepared, source, 42, 43, 44, rounds=300, dataset="boston-housing")
            data = load_prepared(prepared)
            sizes = [len(data.contexts[key]["examples"]) for key, _ in data.rounds]
            self.assertEqual((min(sizes), max(sizes)), (50, 150))
            full = data.contexts[data.rounds[sizes.index(150)][0]]["examples"]
            self.assertEqual(len(full), len({row["row_id"] for row in full}))
            self.assertEqual(len(full), data.manifest["counts"]["train_pool"])
            for context_id in data.evaluation.values():
                self.assertEqual(len(data.contexts[context_id]["examples"]), 100)

    def test_grouped_v2_artifacts_keep_their_fixed_schedule_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp) / "prepared"
            prepare(prepared, None, 42, 43, 44, rounds=1, context_size=100)
            path = prepared / "schedule.json"
            plan = read_json(path)
            plan["context_size"] = plan.pop("evaluation_context_size")
            del plan["train_context_range"]
            write_json(path, plan)
            manifest_path = prepared / "manifest.json"
            manifest = read_json(manifest_path)
            manifest["version"] = "grouped-v2"
            manifest["files"]["schedule.json"] = file_hash(path)
            write_json(manifest_path, manifest)
            data = load_prepared(prepared)
            self.assertEqual(len(data.contexts[data.rounds[0][0]]["examples"]), 100)
            self.assertEqual(set(data.schedule), {"sha256", "rounds", "queries_per_round", "evaluation_contexts"})

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from opd_tfm.artifacts import read_json, read_rows, write_json
from opd_tfm.data import load_prepared, prepare
from opd_tfm.evaluate import compare, evaluate, metrics, pair_rows, student_checkpoint
from opd_tfm.numeric import PROTOCOL_VERSION
from opd_tfm.prompt import TEMPLATE_VERSION
from opd_tfm.teacher import build_cache


class EvaluationTests(unittest.TestCase):
    def test_local_paired_baselines_cover_every_validation_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root / "prepared", None, 42, 43, 44, rounds=2)
            build_cache(root / "prepared", None, root / "teacher", None, "cpu", 45)
            args = SimpleNamespace(prepared=root / "prepared", cache=root / "teacher", tier=None,
                                   split="val", model=None, checkpoint=None, method="median", out=root / "median")
            evaluate(args)
            args.method, args.out = "teacher", root / "teacher-eval"
            evaluate(args)
            compare(root / "median", root / "teacher-eval", root / "pair")
            result = read_json(root / "pair/metrics.json")
            self.assertEqual(result["n"], 100)
            self.assertLess(result["true_mae_delta"], 0)
            self.assertEqual(result["candidate_metrics"]["teacher_mae"], 0)
            self.assertEqual(len(read_rows(root / "pair/paired.jsonl")), 100)

            args.split, args.out = "test", root / "test-eval"
            evaluate(args)
            data = load_prepared(args.prepared)
            test_rows = read_rows(args.out / "predictions.jsonl")
            self.assertEqual(len(test_rows), 150)
            self.assertEqual({row["context_id"] for row in test_rows}, {data.evaluation["test"]})
            self.assertNotIn(data.evaluation["test"], {context_id for context_id, _ in data.rounds})

    def test_two_context_sizes_can_pair_only_the_same_validation_baseline_and_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference, candidate = root / "val-100", root / "val-128"
            for size, destination in ((100, reference), (128, candidate)):
                prepared, cache = root / f"prepared-{size}", root / f"teacher-{size}"
                prepare(prepared, None, 42, 43, 44, context_size=size, rounds=1)
                build_cache(prepared, None, cache, None, "cpu", 45)
                evaluate(SimpleNamespace(prepared=prepared, cache=cache, tier=None, split="val",
                                         model=None, checkpoint=None, method="teacher", out=destination))

            compare(reference, candidate, root / "pair")
            self.assertEqual(read_json(root / "pair/metrics.json")["n"], 100)
            manifest = read_json(candidate / "manifest.json")
            write_json(candidate / "manifest.json", dict(manifest, query_sha256="changed-features"))
            with self.assertRaisesRegex(ValueError, "query_sha256"):
                compare(reference, candidate, root / "query-mismatch")
            write_json(candidate / "manifest.json", dict(manifest, method="median"))
            with self.assertRaisesRegex(ValueError, "same validation baseline"):
                compare(reference, candidate, root / "method-mismatch")
            write_json(candidate / "manifest.json", dict(manifest, checkpoint={"method": "sft"}))
            with self.assertRaisesRegex(ValueError, "same validation baseline"):
                compare(reference, candidate, root / "trained-mismatch")

    def test_scheduled_checkpoint_accepts_its_heldout_context_and_verifies_the_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = {"predictions_sha256": "teacher", "prepared_sha256": "prepared"}
            schedule = {"sha256": "schedule", "evaluation_contexts": {"val": "val", "test": "heldout"}}
            write_json(root / "checkpoint.json", {
                "method": "sft", "schedule": schedule, "weights": {}, "model_fingerprints": {},
                "cache_sha256": "teacher", "prepared_sha256": "prepared",
                "template": TEMPLATE_VERSION, "numeric_protocol": PROTOCOL_VERSION,
            })
            weights, _ = student_checkpoint(root, "sft", {"context_id": "heldout"}, cache, {}, schedule)
            self.assertEqual(weights, root / "weights")
            with self.assertRaisesRegex(ValueError, "outside the prepared schedule"):
                student_checkpoint(root, "sft", {"context_id": "training"}, cache, {}, schedule)
            with self.assertRaisesRegex(ValueError, "schedule"):
                student_checkpoint(root, "sft", {"context_id": "heldout"}, cache, {}, dict(schedule, sha256="other"))

    def test_trained_comparisons_require_matching_context_and_teacher_cache(self):
        rows = [{"row_id": "a", "prediction": 1.0, "true_target": 2.0, "teacher_pred": 1.5,
                 "used_fallback": False, "finish_status": "eos", "completion_tokens": 2, "seconds": 0.1}]
        reference = {
            "run_id": "sft", "method": "sft", "split": "test", "prepared_sha256": "data", "truth_sha256": "truth",
            "template": "regression-v1", "numeric_protocol": "two-decimal-v1", "model_fingerprints": {"model": "base"},
            "checkpoint": {"mode": "lora", "training_seed": 46, "schedule": {"sha256": "rounds"}, "step": 2},
            "context_id": "test-context", "cache_sha256": "teacher-cache",
        }
        candidate = dict(reference, run_id="grpo", method="grpo")
        cases = (
            (dict(candidate, context_id="64", cache_sha256="64-cache"), "same context"),
            (dict(candidate, cache_sha256="other-cache"), "same teacher cache"),
            (dict(candidate, checkpoint=dict(candidate["checkpoint"], schedule={"sha256": "other"})), "schedule"),
            (dict(candidate, checkpoint=dict(candidate["checkpoint"], step=1)), "completed schedule rounds"),
            (candidate, None),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for candidate_meta, error in cases:
                with self.subTest(error=error), patch("opd_tfm.evaluate._evaluation",
                                                       side_effect=[(reference, rows), (candidate_meta, rows)]):
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            compare(root / "sft", root / "grpo", root / "pair")
                    else:
                        compare(root / "sft", root / "grpo", root / "pair")
                        self.assertEqual(read_json(root / "pair/metrics.json")["n"], 1)

    def test_formal_metrics_keep_fallback_rows_in_denominator(self):
        rows = [{"row_id": "a", "prediction": 1.0, "true_target": 2.0, "teacher_pred": 1.5,
                 "used_fallback": False, "finish_status": "eos", "completion_tokens": 2, "seconds": 0.1},
                {"row_id": "b", "prediction": 0.0, "true_target": 4.0, "teacher_pred": 3.5,
                 "used_fallback": True, "finish_status": "engine_error", "completion_tokens": 0, "seconds": 0.2}]
        result = metrics(rows)
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["valid_mae"], 1.0)
        self.assertEqual(result["mae"], 2.5)
        self.assertEqual(result["valid_rate"], 0.5)
        with self.assertRaisesRegex(ValueError, "identical unique row IDs"):
            pair_rows(rows, rows[:1])

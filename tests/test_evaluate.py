import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from opd_tfm.artifacts import read_json, read_rows
from opd_tfm.data import prepare
from opd_tfm.evaluate import compare, evaluate, metrics, pair_rows
from opd_tfm.teacher import build_cache


class EvaluationTests(unittest.TestCase):
    def test_local_paired_baselines_cover_every_validation_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root / "prepared", None, 42, 43, 44)
            build_cache(root / "prepared", "64", root / "teacher", None, "cpu", 45)
            args = SimpleNamespace(prepared=root / "prepared", cache=root / "teacher", tier="64",
                                   split="val", model=None, checkpoint=None, method="median", out=root / "median")
            evaluate(args)
            args.method, args.out = "teacher", root / "teacher-eval"
            evaluate(args)
            compare(root / "median", root / "teacher-eval", root / "pair")
            result = read_json(root / "pair/metrics.json")
            self.assertEqual(result["n"], 128)
            self.assertLess(result["true_mae_delta"], 0)
            self.assertEqual(result["candidate_metrics"]["teacher_mae"], 0)
            self.assertEqual(len(read_rows(root / "pair/paired.jsonl")), 128)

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

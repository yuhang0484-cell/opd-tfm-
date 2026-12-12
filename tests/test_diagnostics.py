import unittest

from opd_tfm.diagnostics import summarize_groups


class DiagnosticTests(unittest.TestCase):
    def test_equal_error_and_repeated_invalid_groups(self):
        records = []
        for group, predictions, scores in (("a", ["9.00", "11.00"], [-1.0, -1.0]),
                                          ("b", ["", ""], [-990.0, -990.0])):
            for i, (value, score) in enumerate(zip(predictions, scores, strict=True)):
                records.append({
                    "group_id": group, "candidate": i, "row_id": group, "context_id": "c",
                    "numeric_prediction": value, "score": score, "valid_numeric": int(bool(value)),
                    "response_ids": [1, 2], "sampled_tokens_received": 2,
                    "old_logprob_abs_diff": [0.001, 0.003],
                })
        summary = summarize_groups(records, 2, 2)
        self.assertEqual(summary["opd/zero_variance_fraction"], 1)
        self.assertEqual(summary["opd/unique_numeric_per_group"], 1)
        self.assertEqual(summary["opd/all_invalid_fraction"], 0.5)
        self.assertEqual(summary["opd/old_logprob_abs_max"], 0.003)
        with self.assertRaisesRegex(ValueError, "2 distinct"):
            summarize_groups(records[:-1], 2, 2)

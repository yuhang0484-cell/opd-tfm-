import tempfile
import unittest
from pathlib import Path

from opd_tfm.artifacts import object_hash
from opd_tfm.data import PreparedData, load_prepared, prepare
from opd_tfm.export import make_examples
from opd_tfm.prompt import render_prompt
from opd_tfm.teacher import build_cache, match_cache


class Tokenizer:
    eos_token_id = 256

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": True, "add_generation_prompt": True,
                          "return_dict": False, "enable_thinking": False}
        return list(messages[0]["content"].encode()) + [257]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


class ExportTests(unittest.TestCase):
    def test_sft_prefix_is_exactly_the_grpo_prompt_and_test_only_scans_lengths(self):
        tokenizer = Tokenizer()
        row = {"row_id": "row", "features": ["-1.000"]}
        context = {"context_id": "id", "columns": ["x"],
                   "examples": [{"row_id": "example", "features": ["1.00"], "target": "2.123"}]}
        queries = {"adapt": [row], "val": [row], "test": [row]}
        data = PreparedData({"dataset": "synthetic"}, "100", queries, {"id": context}, {"val": "id", "test": "id"}, [])
        cache = {("id", "row"): {"teacher_pred": -1.005}}
        rl, sft, lengths, _ = make_examples(data, cache, tokenizer, 32752)
        self.assertEqual(rl["test"], [])
        self.assertEqual(sft["test"], [])
        self.assertEqual(lengths["test"]["max"], lengths["adapt"]["max"])
        record = sft["adapt"][0]
        self.assertEqual(rl["adapt"][0]["prompt"], render_prompt(context, row, "synthetic"))
        self.assertEqual(rl["adapt"][0]["extra_info"]["prompt_sha256"],
                         object_hash(record["input_ids"][:record["prompt_length"]]))
        self.assertEqual(bytes(record["input_ids"][record["prompt_length"]:-1]), b"-1.01")
        self.assertEqual(record["input_ids"][-1], tokenizer.eos_token_id)
        with self.assertRaisesRegex(ValueError, "row=row prompt_tokens="):
            make_examples(data, cache, tokenizer, 10)

    def test_both_exports_keep_the_same_round_order_and_teacher_value(self):
        from opd_tfm.numeric import round_display

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root / "data", None, 42, 43, 44, rounds=3, queries_per_round=4)
            build_cache(root / "data", None, root / "cache", None, "cpu", 45)
            data = load_prepared(root / "data")
            _, cache = match_cache(root / "data", data, root / "cache")
            grpo, sft, _, _ = make_examples(data, cache, Tokenizer(), 32752)
            expected = [(number, context["context_id"], row["row_id"])
                        for context, row, number in data.examples("adapt")]
            for sft_row, grpo_row, key in zip(sft["adapt"], grpo["adapt"], expected, strict=True):
                round_number, context_id, row_id = key
                fields = ("round", "context_id", "row_id")
                self.assertEqual(tuple(sft_row[name] for name in fields), key)
                self.assertEqual(tuple(grpo_row["extra_info"][name] for name in fields), key)
                prefix = sft_row["prompt_length"]
                self.assertEqual(object_hash(sft_row["input_ids"][:prefix]), grpo_row["extra_info"]["prompt_sha256"])
                value = round_display(cache[context_id, row_id]["teacher_pred"])
                self.assertEqual(bytes(sft_row["input_ids"][prefix:-1]).decode(), value)

import unittest

from opd_tfm.artifacts import object_hash
from opd_tfm.export import make_examples
from opd_tfm.prompt import render_prompt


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
        cache = {("id", "row"): {"teacher_pred": -1.005}}
        rl, sft, lengths, _ = make_examples(context, queries, cache, "synthetic", tokenizer, 32752)
        self.assertEqual(rl["test"], [])
        self.assertEqual(sft["test"], [])
        self.assertEqual(lengths["test"]["max"], lengths["adapt"]["max"])
        record = sft["adapt"][0]
        self.assertEqual(rl["adapt"][0]["prompt"], render_prompt(context, row))
        self.assertEqual(rl["adapt"][0]["extra_info"]["prompt_sha256"],
                         object_hash(record["input_ids"][:record["prompt_length"]]))
        self.assertEqual(bytes(record["input_ids"][record["prompt_length"]:-1]), b"-1.01")
        self.assertEqual(record["input_ids"][-1], tokenizer.eos_token_id)
        with self.assertRaisesRegex(ValueError, "row=row prompt_tokens="):
            make_examples(context, queries, cache, "synthetic", tokenizer, 10)

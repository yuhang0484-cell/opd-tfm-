import tempfile
import unittest
from pathlib import Path

from opd_tfm.artifacts import object_hash, write_json
from opd_tfm.data import PreparedData, load_prepared, prepare
from opd_tfm.export import EXPORT_VERSION, RESPONSE_TOKENS, make_examples, read_export
from opd_tfm.numeric import PROTOCOL_VERSION
from opd_tfm.prompt import TEMPLATE_VERSION, render_prompt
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
    def test_concrete_instructs_a_numeric_first_character_within_the_existing_budget(self):
        context = {"columns": ["cement"], "examples": [{"features": ["1"], "target": "10"}]}
        query = {"features": ["2"]}
        prompt = render_prompt(context, query, "uci-concrete-165")[0]["content"]
        answer_instructions = prompt.split("Query mix\ncement=2\n\n")[1]
        self.assertIn("Start your response immediately with a digit.", answer_instructions)
        self.assertIn("two digits after the decimal point", answer_instructions)
        self.assertIn("Do not include an explanation", answer_instructions)
        self.assertEqual(RESPONSE_TOKENS, 16)

    def test_exports_from_other_prompts_require_reexport(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for template in ("regression-v1", "regression-v2", "regression-mixed-v1"):
                with self.subTest(template=template):
                    write_json(root / "manifest.json", {
                        "version": EXPORT_VERSION, "template": template,
                        "numeric_protocol": PROTOCOL_VERSION, "files": {},
                    })
                    with self.assertRaisesRegex(ValueError, "incompatible with the current template"):
                        read_export(root)

    def test_kumo_export_cannot_enter_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {
                "version": EXPORT_VERSION, "template": TEMPLATE_VERSION,
                "numeric_protocol": PROTOCOL_VERSION, "files": {},
                "teacher": {"kind": "nvidia-kumo-tabular", "statistic": "q500"},
            }
            write_json(root / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "requires TabPFN V2 predictive means"):
                read_export(root)
            manifest["teacher"] = {"kind": "tabpfn-v2", "statistic": "mean"}
            write_json(root / "manifest.json", manifest)
            self.assertEqual(read_export(root), manifest)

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
        self.assertIn("a digit or a leading minus sign", rl["adapt"][0]["prompt"][0]["content"])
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

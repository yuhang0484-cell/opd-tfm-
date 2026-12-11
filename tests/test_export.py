import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from opd_tfm.artifacts import object_hash, write_json
from opd_tfm.benchmarks import BENCHMARKS
from opd_tfm.data import PreparedData, load_prepared, prepare
from opd_tfm.export import EXPORT_VERSION, RESPONSE_TOKENS, make_examples, read_export
from opd_tfm.mixed import DATASETS, prepare_mixed
from opd_tfm.numeric import PROTOCOL_VERSION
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
    def test_mixed_teacher_uses_the_query_table_and_training_prefixes_match(self):
        def rows(size, width, offset):
            return [[offset + index] + [0] * (width - 1) + [5] for index in range(size)]

        def predict(examples, targets, queries):
            self.assertEqual(len({int(row[0]) // 10_000 for row in examples + queries}), 1)
            self.assertEqual(len({len(row) for row in examples + queries}), 1)
            return [5.0] * len(queries)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "source"
            raw.touch()
            for index, name in enumerate(sorted(DATASETS), 1):
                if name == "uci-concrete-165":
                    with patch("opd_tfm.data.concrete_table", return_value=rows(1030, 8, index * 10_000)):
                        prepare(root / name, raw, 42, 43, 44)
                else:
                    benchmark = BENCHMARKS[name]
                    size = 506 if name == "boston-housing" else 1030
                    raw_rows = list(enumerate(rows(size, len(benchmark.columns), index * 10_000)))
                    with patch.dict(BENCHMARKS, {name: replace(benchmark, read=lambda _: (raw_rows, None))}):
                        prepare(root / name, raw, 42, 43, 44, dataset=name)
            prepared = root / "mixed"
            prepare_mixed([root / name for name in DATASETS], prepared, 2, 4, 43, 47)
            data = load_prepared(prepared)
            self.assertEqual(data.schedule["queries_per_round"], 24)
            self.assertEqual(data.schedule["batches_per_round"], 6)
            count = Counter()
            for context, row, number in data.examples("adapt"):
                self.assertEqual(context["tables"].keys(), DATASETS)
                self.assertIn(sum(len(table["examples"]) for table in context["tables"].values()), range(50, 151))
                count[number, row["dataset"]] += 1
            self.assertEqual(count, {(number, name): 4 for number in (1, 2) for name in DATASETS})
            cache_dir = root / "cache"
            with patch("opd_tfm.teacher.teacher_predictor", return_value=({"kind": "nvidia-kumo-tabular"}, predict)):
                build_cache(prepared, None, cache_dir, "cpu", 45)
            _, cache = match_cache(prepared, data, cache_dir)
            grpo, sft, _, _ = make_examples(data, cache, Tokenizer(), 32752)
            for index, (rollout, supervised) in enumerate(zip(grpo["adapt"], sft["adapt"], strict=True)):
                self.assertEqual(rollout["extra_info"]["batch_step"], index // 4 + 1)
                self.assertEqual(rollout["extra_info"]["dataset"], rollout["data_source"])
                self.assertEqual(rollout["extra_info"]["prompt_sha256"],
                                 object_hash(supervised["input_ids"][:supervised["prompt_length"]]))
                message = rollout["prompt"][0]["content"]
                self.assertTrue(all(f"[{name}] (target unit:" in message for name in DATASETS))
            self.assertEqual(len(grpo["adapt"]), 48)
            self.assertEqual(grpo["test"], [])

    def test_concrete_instructs_a_numeric_first_character_within_the_existing_budget(self):
        context = {"columns": ["cement"], "examples": [{"features": ["1"], "target": "10"}]}
        query = {"features": ["2"]}
        prompt = render_prompt(context, query, "uci-concrete-165")[0]["content"]
        answer_instructions = prompt.split("Query mix\ncement=2\n\n")[1]
        self.assertIn("Start your response immediately with a digit.", answer_instructions)
        self.assertIn("two digits after the decimal point", answer_instructions)
        self.assertIn("Do not include an explanation", answer_instructions)
        self.assertEqual(RESPONSE_TOKENS, 16)

    def test_export_from_the_previous_prompt_requires_reexport(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "manifest.json", {
                "version": EXPORT_VERSION, "template": "regression-v1",
                "numeric_protocol": PROTOCOL_VERSION, "files": {},
            })
            with self.assertRaisesRegex(ValueError, "incompatible with the current template"):
                read_export(root)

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
            build_cache(root / "data", None, root / "cache", "cpu", 45)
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

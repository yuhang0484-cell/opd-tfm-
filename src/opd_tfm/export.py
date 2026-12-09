"""Preflight full prompt lengths and export matched GRPO and completion-only SFT data."""

import math
from pathlib import Path

from .artifacts import file_hash, new_artifact, object_hash, read_json, verify_hash, write_json
from .data import load_prepared
from .numeric import PROTOCOL_VERSION, domain_for, round_display
from .prompt import TEMPLATE_VERSION, prompt_ids, render_prompt
from .teacher import match_cache

RESPONSE_TOKENS = 16
MODEL_WINDOW = 32768
EXPORT_VERSION = "training-data-v1"


def load_tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model), local_files_only=True)


def tokenizer_identity(model):
    model = Path(model).resolve(strict=True)
    names = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    hashes = {name: file_hash(model / name) for name in names if (model / name).is_file()}
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= hashes.keys():
        raise ValueError("Expected a local Qwen3-8B Hugging Face snapshot")
    config = read_json(model / "config.json")
    if config["model_type"] != "qwen3" or config["hidden_size"] != 4096 or config["num_hidden_layers"] != 36:
        raise ValueError("This experiment's base model must be Qwen3-8B")
    return hashes


def model_identity(model):
    """Record the exact local tokenizer and base-model weights used for this export."""
    model = Path(model).resolve(strict=True)
    hashes = tokenizer_identity(model)
    weight_files = sorted(model.glob("*.safetensors"))
    if not weight_files:
        raise ValueError("Expected Qwen3-8B safetensors in the local snapshot")
    # Hash the weights for local snapshots as well as for Hugging Face cache paths.
    hashes.update({path.name: file_hash(path) for path in weight_files})
    return hashes


def length_summary(lengths):
    values = sorted(lengths)
    return {name: values[math.ceil(len(values) * p) - 1]
            for name, p in (("p50", 0.5), ("p95", 0.95), ("max", 1))}



def scan_lengths(prepared, model, destination):
    identity = tokenizer_identity(model)
    tokenizer = load_tokenizer(model)
    summaries = {}
    for tier in ("full", "64"):
        _, context, queries = load_prepared(prepared, tier)
        lengths = {}
        for split, rows in queries.items():
            values = []
            for row in rows:
                size = len(prompt_ids(tokenizer, render_prompt(context, row)))
                if size + RESPONSE_TOKENS > MODEL_WINDOW:
                    raise ValueError(f"context={context['context_id']} row={row['row_id']} prompt_tokens={size}")
                values.append(size)
            lengths[split] = length_summary(values)
        summaries[tier] = {"context_id": context["context_id"], "context_size": len(context["examples"]),
                           "token_lengths": lengths}
    with new_artifact(destination) as out:
        write_json(out / "lengths.json", {"template": TEMPLATE_VERSION, "tokenizer": identity,
                                         "prepared_sha256": file_hash(Path(prepared) / "manifest.json"),
                                         "model_window": MODEL_WINDOW, "response_limit": RESPONSE_TOKENS,
                                         "tiers": summaries})

def make_examples(context, queries, cache, dataset, tokenizer, prompt_limit):
    domain = domain_for(dataset)
    eos = tokenizer.eos_token_id
    if not isinstance(eos, int):
        raise ValueError("The Qwen tokenizer must define an EOS token ID")
    rl, sft, lengths, totals = {}, {}, {}, []
    for split, rows in queries.items():
        rl[split], sft[split], lengths[split] = [], [], []
        for row in rows:
            key = (context["context_id"], row["row_id"])
            messages = render_prompt(context, row)
            ids = prompt_ids(tokenizer, messages)
            size = len(ids)
            if size > prompt_limit:
                raise ValueError(f"context={key[0]} row={key[1]} prompt_tokens={size} limit={prompt_limit}")
            lengths[split].append(size)
            if split == "test":
                continue
            extra = {"context_id": key[0], "row_id": key[1], "split": split, "prompt_sha256": object_hash(ids)}
            rl[split].append({
                "data_source": dataset, "prompt": messages, "extra_info": extra,
                "reward_model": {"ground_truth": ""},
            })
            display = round_display(cache[key]["teacher_pred"])
            if not domain.accept(display, "numeric_stop").display:
                raise ValueError(f"Teacher SFT target {display} outside the numeric domain for {key}")
            completion = tokenizer.encode(display, add_special_tokens=False)
            if tokenizer.decode(completion, clean_up_tokenization_spaces=False) != display or eos in completion:
                raise ValueError(f"Completion tokenization did not round-trip for {key}")
            completion.append(eos)
            if len(completion) > RESPONSE_TOKENS or len(ids) + len(completion) > MODEL_WINDOW:
                raise ValueError(f"SFT sequence exceeded its budget for {key}")
            totals.append(size + len(completion))
            sft[split].append({"input_ids": ids + completion, "prompt_length": size, "row_id": key[1]})
    return rl, sft, {split: length_summary(seq) for split, seq in lengths.items()}, max(totals)


def export_training(prepared, tier, cache_dir, model, destination, max_prompt_length=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    manifest, context, queries = load_prepared(prepared, tier)
    meta, cache = match_cache(prepared, context, queries, cache_dir)
    identity = model_identity(model)
    tokenizer = load_tokenizer(model)
    upper = MODEL_WINDOW - RESPONSE_TOKENS
    limit = upper if max_prompt_length is None else max_prompt_length
    if not 0 < limit <= upper:
        raise ValueError(f"Prompt limit must be between 1 and {upper}")
    rl, sft, lengths, sft_max = make_examples(context, queries, cache, manifest["dataset"], tokenizer, limit)
    with new_artifact(destination) as root:
        for method, records in (("grpo", rl), ("sft", sft)):
            for split in ("adapt", "val"):
                pq.write_table(pa.Table.from_pylist(records[split]), root / f"{method}-{split}.parquet")
        write_json(root / "manifest.json", {
            "version": EXPORT_VERSION, "template": TEMPLATE_VERSION, "numeric_protocol": PROTOCOL_VERSION,
            "dataset": manifest["dataset"], "prepared_sha256": meta["prepared_sha256"],
            "context_id": context["context_id"], "tier": tier, "context_size": len(context["examples"]),
            "cache_sha256": meta["predictions_sha256"], "teacher": meta["teacher"],
            "counts": manifest["counts"], "model_fingerprints": identity, "token_lengths": lengths,
            "prompt_limit": max(v["max"] for v in lengths.values()) if max_prompt_length is None else limit,
            "response_limit": RESPONSE_TOKENS, "sft_max": sft_max,
            "files": {path.name: file_hash(path) for path in sorted(root.glob("*.parquet"))},
        })


def read_export(root):
    manifest = read_json(root / "manifest.json")
    versions = (manifest["version"], manifest["template"], manifest["numeric_protocol"])
    if versions != (EXPORT_VERSION, TEMPLATE_VERSION, PROTOCOL_VERSION):
        raise ValueError("Training export is incompatible with the current template or numeric protocol")
    for name, digest in manifest["files"].items():
        verify_hash(root, name, digest)
    return manifest

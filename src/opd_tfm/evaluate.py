"""Greedy checkpoint evaluation and same-row comparisons."""

import logging
import math
import time
from collections import Counter
from pathlib import Path
from statistics import mean, median, variance

from .artifacts import file_hash, new_artifact, read_json, read_rows, verify_hash, write_json, write_rows
from .benchmarks import target_unit
from .data import load_prepared, prepared_file
from .export import MODEL_WINDOW, RESPONSE_TOKENS, load_tokenizer, model_identity
from .numeric import PROTOCOL_VERSION, NumericResult, domain_for, finish, prefix_text, round_display, score
from .prompt import TEMPLATE_VERSION, prompt_ids, render_prompt, training_template
from .teacher import match_cache


logger = logging.getLogger(__name__)


def metrics(rows):
    valid = [row for row in rows if not row["used_fallback"]]
    errors = [abs(row["prediction"] - row["true_target"]) for row in rows]
    return {
        "n": len(rows), "n_valid": len(valid), "valid_rate": len(valid) / len(rows),
        "mae": mean(errors), "rmse": math.sqrt(mean(error * error for error in errors)),
        "teacher_mae": mean(abs(row["prediction"] - row["teacher_pred"]) for row in rows),
        "valid_mae": mean(abs(row["prediction"] - row["true_target"]) for row in valid) if valid else None,
        "teacher_2dp_mae": mean(abs(float(round_display(row["teacher_pred"])) - row["true_target"]) for row in rows),
        "finish_counts": dict(Counter(row["finish_status"] for row in rows)),
        "generated_tokens": sum(row["completion_tokens"] for row in rows),
        "wall_seconds": sum(row["seconds"] for row in rows),
    }


def student_checkpoint(root, method, context, cache, model_fingerprints, schedule=None, template=TEMPLATE_VERSION):
    root = Path(root)
    info = read_json(root / "checkpoint.json")
    matches = {
        "method": method, "cache_sha256": cache["predictions_sha256"],
        "model_fingerprints": model_fingerprints, "prepared_sha256": cache["prepared_sha256"],
        "template": template, "numeric_protocol": PROTOCOL_VERSION,
    }
    if schedule is None:
        matches["context_id"] = context["context_id"]
    else:
        if context["context_id"] not in schedule["evaluation_contexts"].values():
            raise ValueError("Evaluation context is outside the prepared schedule")
        matches["schedule"] = schedule
    for field, expected in matches.items():
        if info.get(field) != expected:
            raise ValueError(f"Saved checkpoint does not match this evaluation: {field}")
    weights = root / "weights"
    for name, digest in info["weights"].items():
        verify_hash(weights, name, digest)
    return weights, info


def build_generator(base_model, weights, adapter, device, domain, temperature=0.0):
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig, StoppingCriteria, StoppingCriteriaList

    tokenizer = load_tokenizer(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        str(weights), local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(device)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    if not eos_ids:
        raise ValueError("Evaluation model has no native EOS token IDs")
    sampling = {"temperature": temperature, "top_k": 0, "top_p": 1.0} if temperature else {}
    config = GenerationConfig(
        do_sample=bool(temperature), max_new_tokens=RESPONSE_TOKENS, eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id, **sampling,
    )

    def decode(response):
        return tokenizer.decode(response, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    class NumericStop(StoppingCriteria):
        def __init__(self, prefix):
            self.prefix = prefix
            self.hit = False

        def __call__(self, input_ids, scores, **kwargs):
            self.hit = prefix_text(decode(input_ids[0, self.prefix:].tolist())) is not None
            return torch.full((1,), self.hit, dtype=torch.bool, device=input_ids.device)

    @torch.inference_mode()
    def generate(messages, row_id):
        ids = prompt_ids(tokenizer, messages)
        if len(ids) + RESPONSE_TOKENS > MODEL_WINDOW:
            raise ValueError(f"Evaluation prompt exceeds context window row={row_id} prompt_tokens={len(ids)}")
        input_ids = torch.tensor([ids], device=device)
        criterion = NumericStop(len(ids))
        start = time.monotonic()
        for attempt in range(2):
            try:
                generated = model.generate(
                    input_ids, attention_mask=torch.ones_like(input_ids), generation_config=config,
                    stopping_criteria=StoppingCriteriaList([criterion]),
                )
                break
            except RuntimeError:
                logger.exception("Evaluation generation failed row=%s attempt=%s", row_id, attempt + 1)
                if attempt:
                    return NumericResult("engine_error"), len(ids), 0, time.monotonic() - start
        tokens = generated[0, len(ids):].tolist()
        if not tokens:
            raise RuntimeError(f"Model returned no completion for row {row_id}")
        ended = "numeric_stop" if criterion.hit else "eos" if tokens[-1] in eos_ids else "length"
        return finish(decode(tokens), ended, domain), len(ids), len(tokens), time.monotonic() - start

    return generate


def evaluation_source(root, data, dataset):
    if data.manifest["dataset"] == "mixed":
        if dataset not in data.sources:
            raise ValueError("Select a dataset with --dataset when evaluating a mixed run")
        return data.sources[dataset]
    if dataset is not None and dataset != data.manifest["dataset"]:
        raise ValueError("Evaluation dataset differs from the prepared dataset")
    return Path(root), data


def evaluate(args):
    prepared = load_prepared(args.prepared, args.tier)
    root, data = evaluation_source(args.prepared, prepared, getattr(args, "dataset", None))
    manifest = data.manifest
    dataset = manifest["dataset"]
    unit = target_unit(dataset)
    context = data.contexts[data.evaluation[args.split]]
    cache_meta, cache = match_cache(args.prepared, prepared, args.cache)
    truth_path = prepared_file(root, manifest, f"truth/{args.split}.jsonl")
    truth = {row["row_id"]: float(row["true_target"]) for row in read_rows(truth_path)}
    rows = data.queries[args.split]
    if set(truth) != {row["row_id"] for row in rows}:
        raise ValueError("Evaluation truth does not match the query rows")

    baseline = median(float(row["target"]) for row in context["examples"])
    domain = domain_for(dataset)
    checkpoint = None
    identity = None
    if args.method in {"median", "teacher"}:
        if args.model or args.checkpoint:
            raise ValueError("Baseline evaluation uses only the context and teacher cache")
        generate = None
    else:
        if args.model is None:
            raise ValueError("Student evaluation requires the local base Qwen snapshot")
        identity = model_identity(args.model)
        weights, adapter = args.model, None
        if args.method == "base" and args.checkpoint is not None:
            raise ValueError("Base evaluation uses the original Qwen snapshot")
        if args.method in {"sft", "grpo"}:
            if args.checkpoint is None:
                raise ValueError("SFT or GRPO evaluation requires its exported checkpoint")
            weights, checkpoint = student_checkpoint(
                args.checkpoint, args.method, context, cache_meta, identity, prepared.schedule,
                training_template(prepared.manifest["dataset"]),
            )
            if checkpoint["mode"] == "lora":
                adapter = weights / "lora_adapter"
        generate = build_generator(args.model, weights, adapter, args.device, domain)

    records = []
    for row in rows:
        row_id, context_id = row["row_id"], context["context_id"]
        pred = cache[context_id, row_id]["teacher_pred"]
        if generate is None:
            estimate = pred if args.method == "teacher" else baseline
            used_fallback, status, p_tokens, c_tokens, seconds = False, args.method, 0, 0, 0.0
        else:
            result, p_tokens, c_tokens, seconds = generate(render_prompt(context, row, dataset), row_id)
            used_fallback = result.display is None
            estimate = baseline if used_fallback else float(result.display)
            status = result.status
        records.append({
            "run_id": args.out.name, "split": args.split, "row_id": row_id, "context_id": context_id,
            "true_target": truth[row_id], "teacher_pred": pred, "prediction": estimate,
            "finish_status": status, "used_fallback": used_fallback,
            "prompt_tokens": p_tokens, "completion_tokens": c_tokens, "seconds": seconds,
        })
    with new_artifact(args.out) as output:
        write_rows(output / "predictions.jsonl", records)
        write_json(output / "metrics.json", {"target_unit": unit, **metrics(records)})
        write_json(output / "manifest.json", {
            "run_id": args.out.name, "method": args.method, "split": args.split, "tier": data.tier,
            "dataset": dataset, "target_unit": unit, "dataset_sha256": manifest["dataset_sha256"],
            "query_sha256": manifest["files"][f"queries/{args.split}.jsonl"],
            "context_id": context["context_id"], "context_size": len(context["examples"]),
            "prepared_sha256": cache_meta["prepared_sha256"], "cache_sha256": cache_meta["predictions_sha256"],
            "predictions_sha256": file_hash(output / "predictions.jsonl"), "truth_sha256": file_hash(truth_path),
            "model_fingerprints": identity, "checkpoint": checkpoint,
            "eval_backend": "transformers-greedy" if generate is not None else None,
            "template": TEMPLATE_VERSION, "numeric_protocol": PROTOCOL_VERSION,
        })


def _evaluation(directory):
    meta = read_json(directory / "manifest.json")
    rows = read_rows(verify_hash(directory, "predictions.jsonl", meta["predictions_sha256"]))
    return meta, rows


def pair_rows(reference, candidate):
    left = {row["row_id"]: row for row in reference}
    right = {row["row_id"]: row for row in candidate}
    if left.keys() != right.keys() or not left or len(left) != len(reference) or len(right) != len(candidate):
        raise ValueError("Paired evaluations need identical unique row IDs")
    paired = []
    for row_id, source in left.items():
        target = right[row_id]
        truth = source["true_target"]
        if truth != target["true_target"]:
            raise ValueError(f"Paired evaluations disagree on the target for row {row_id}")
        paired.append({
            "row_id": row_id,
            "true_abs_error_delta": abs(target["prediction"] - truth) - abs(source["prediction"] - truth),
            "teacher_abs_error_delta": abs(target["prediction"] - target["teacher_pred"])
                                       - abs(source["prediction"] - source["teacher_pred"]),
        })
    return paired


def compare(reference, candidate, destination):
    left, left_rows = _evaluation(reference)
    right, right_rows = _evaluation(candidate)
    for key in ("truth_sha256", "split", "template", "numeric_protocol"):
        if left[key] != right[key]:
            raise ValueError(f"Paired evaluations differ on {key}")
    if left.get("dataset") != right.get("dataset"):
        raise ValueError("Paired evaluations require the same dataset")
    if left["prepared_sha256"] != right["prepared_sha256"]:
        if (left["split"] != "val" or left["method"] != right["method"]
                or left["method"] not in {"median", "teacher", "base"}
                or left["checkpoint"] or right["checkpoint"]):
            raise ValueError("Different prepared plans can only pair the same validation baseline")
        for key in ("dataset", "dataset_sha256", "query_sha256"):
            if not left.get(key) or left[key] != right.get(key):
                raise ValueError(f"Validation baselines differ on {key}")
    if left["model_fingerprints"] and right["model_fingerprints"]:
        if left["model_fingerprints"] != right["model_fingerprints"]:
            raise ValueError("Paired student comparisons require the same base model")
    same_context = left["context_id"] == right["context_id"]
    if not same_context and (left["checkpoint"] or right["checkpoint"]):
        raise ValueError("Comparisons involving a trained checkpoint require the same context")
    if same_context and left["cache_sha256"] != right["cache_sha256"]:
        raise ValueError("Same-context comparisons require the same teacher cache")
    if left["checkpoint"] and right["checkpoint"]:
        for key in ("mode", "training_seed", "schedule"):
            if left["checkpoint"].get(key) != right["checkpoint"].get(key):
                raise ValueError(f"Paired trained checkpoints differ on {key}")
        if (left["checkpoint"].get("schedule") and left["method"] != right["method"]
                and left["checkpoint"]["step"] != right["checkpoint"]["step"]):
            raise ValueError("Paired SFT and GRPO need the same number of completed schedule rounds")
    paired = pair_rows(left_rows, right_rows)
    left_metrics, right_metrics = metrics(left_rows), metrics(right_rows)
    with new_artifact(destination) as out:
        write_rows(out / "paired.jsonl", paired)
        write_json(out / "metrics.json", {
            "n": len(paired), "reference": left["run_id"], "candidate": right["run_id"],
            "target_unit": left.get("target_unit") or right.get("target_unit"),
            "reference_metrics": left_metrics, "candidate_metrics": right_metrics,
            "true_mae_delta": mean(row["true_abs_error_delta"] for row in paired),
            "teacher_mae_delta": mean(row["teacher_abs_error_delta"] for row in paired),
        })



def diagnose(args):
    """Compare candidate diversity and teacher error without updating the student."""
    import torch

    if args.samples < 2 or not 0 < args.temperature <= 2:
        raise ValueError("Sampling diagnostics need at least two candidates and a positive temperature")
    prepared = load_prepared(args.prepared, args.tier)
    _, data = evaluation_source(args.prepared, prepared, getattr(args, "dataset", None))
    context = data.contexts[data.evaluation["val"]]
    cache_meta, cache = match_cache(args.prepared, prepared, args.cache)
    dataset = data.manifest["dataset"]
    domain = domain_for(dataset)
    fingerprints = model_identity(args.model)
    torch.manual_seed(args.seed)
    generate = build_generator(args.model, args.model, None, args.device, domain, args.temperature)
    records, variances, distinct = [], [], []
    context_id = context["context_id"]
    for row in data.queries["val"]:
        row_id = row["row_id"]
        teacher_pred = cache[context_id, row_id]["teacher_pred"]
        messages = render_prompt(context, row, dataset)
        group, values = [], set()
        for index in range(args.samples):
            result, p_tokens, c_tokens, seconds = generate(messages, row_id)
            if result.status == "engine_error":
                raise RuntimeError(f"Sampling diagnostic has an incomplete validation group for {row_id}")
            rating = score(result, teacher_pred, domain)
            error = abs(float(result.display) - teacher_pred) if result.display is not None else None
            if result.display is not None:
                values.add(result.display)
            records.append({
                "row_id": row_id, "context_id": context_id, "candidate": index, "teacher_pred": teacher_pred,
                "numeric_prediction": result.display, "finish_status": result.status, "reward": rating,
                "teacher_error": error, "prompt_tokens": p_tokens, "completion_tokens": c_tokens, "seconds": seconds,
            })
            group.append(rating)
        distinct.append(len(values))
        variances.append(variance(group))
    errors = [row["teacher_error"] for row in records if row["teacher_error"] is not None]
    with new_artifact(args.out) as output:
        write_rows(output / "candidates.jsonl", records)
        write_json(output / "metrics.json", {
            "context_id": context_id, "cache_sha256": cache_meta["predictions_sha256"],
            "dataset": dataset, "target_unit": target_unit(dataset),
            "model_fingerprints": fingerprints, "temperature": args.temperature, "seed": args.seed,
            "candidates_per_row": args.samples, "groups": len(variances),
            "valid_rate": len(errors) / len(records), "valid_teacher_mae": mean(errors) if errors else None,
            "mean_distinct_values_per_group": mean(distinct), "zero_variance_rate": mean(v == 0 for v in variances),
            "finish_counts": dict(Counter(row["finish_status"] for row in records)),
            "generated_tokens": sum(row["completion_tokens"] for row in records),
            "wall_seconds": sum(row["seconds"] for row in records),
        })

"""Adapt the pinned veRL TransferQueue batch to OPD integrity checks."""

import math
from pathlib import Path

from .artifacts import write_rows
from .diagnostics import summarize_groups


def audit_rollout_batch(transfer_queue, batch, config, step):
    tensor_keys = ("responses", "response_mask", "rollout_log_probs", "old_log_probs")
    fields = [*tensor_keys, "extra_info", "extra_fields"]
    data = transfer_queue.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
    tensors = (data[key].unbind() for key in tensor_keys)
    records = []
    for key, row, extra, ids, mask, rollout, old in zip(
        batch.keys, data["extra_info"].tolist(), data["extra_fields"].tolist(), *tensors, strict=True,
    ):
        group, candidate, output = key.rsplit("_", 2)
        ids, mask, rollout, old = ids.tolist(), mask.tolist(), rollout.tolist(), old.tolist()
        if output != "0" or not (len(ids) == len(mask) == len(rollout) == len(old) > 0) or not all(mask):
            raise ValueError(f"Inconsistent sampled response or loss mask for {key}")
        if not all(math.isfinite(value) for value in rollout + old):
            raise ValueError(f"Non-finite log probabilities for {key}")
        rewards = extra["reward_extra_info"]
        scheduled_step = row.get("batch_step", row.get("round"))
        if scheduled_step is not None and scheduled_step != step:
            raise ValueError(f"Expected the scheduled rollout batch {step}, got {scheduled_step} for {key}")
        records.append({
            "group_id": group, "candidate": int(candidate), "context_id": row["context_id"],
            "row_id": row["row_id"], "response_ids": ids, "response_mask": mask,
            "rollout_logprobs": rollout, "old_logprobs": old,
            "old_logprob_abs_diff": [abs(a - b) for a, b in zip(rollout, old, strict=True)],
            "sampled_tokens_received": extra["opd_sampled_tokens"],
            "stop_reason": extra["opd_stop_reason"], "finish_status": rewards["opd_finish_status"],
            "score": rewards["score"],
            "valid_numeric": rewards["valid_numeric"], "numeric_prediction": rewards["numeric_prediction"],
        })
        if "round" in row:
            records[-1]["round"] = row["round"]
        if "batch_step" in row:
            records[-1].update(batch_step=row["batch_step"], dataset=row["dataset"])

    metrics = summarize_groups(records, config.data.train_batch_size, config.actor_rollout_ref.rollout.n)
    path = Path(config.trainer.default_local_dir).parent / "rollout-audit" / f"step_{step:06d}.jsonl"
    tmp = path.with_suffix(".tmp")
    write_rows(tmp, records)
    tmp.replace(path)
    return metrics

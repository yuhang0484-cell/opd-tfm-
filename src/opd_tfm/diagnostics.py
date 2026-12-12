"""Per-batch integrity checks and diagnostics before actor optimization."""

from collections import defaultdict
from statistics import mean, variance


def summarize_groups(records, batch_size, k):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["group_id"]].append(record)
    if len(grouped) != batch_size:
        raise ValueError(f"Expected {batch_size} rollout groups, got {len(grouped)}")
    values, variances, all_invalid = [], [], []
    for key, group in grouped.items():
        if len(group) != k or {row["candidate"] for row in group} != set(range(k)):
            raise ValueError(f"Expected {k} distinct sampled candidates in rollout group {key}")
        if len({(row["context_id"], row["row_id"]) for row in group}) != 1:
            raise ValueError(f"Rollout group {key} mixes context or adaptation-row identities")
        predictions = {row["numeric_prediction"] for row in group if row["numeric_prediction"] != ""}
        values.append(len(predictions))
        all_invalid.append(not predictions)
        variances.append(variance([row["score"] for row in group]))
    log_prob_diffs = [error for row in records for error in row["old_logprob_abs_diff"]]
    summary = {
        "opd/valid_rate": mean(row["valid_numeric"] for row in records),
        "opd/unique_numeric_per_group": mean(values),
        "opd/reward_sample_variance": mean(variances),
        "opd/zero_variance_fraction": mean(value == 0 for value in variances),
        "opd/all_invalid_fraction": mean(all_invalid),
        "opd/completion_tokens": sum(len(row["response_ids"]) for row in records),
        "opd/sampled_tokens_received": sum(row["sampled_tokens_received"] for row in records),
        "opd/old_logprob_abs_mean": mean(log_prob_diffs),
        "opd/old_logprob_abs_max": max(log_prob_diffs),
    }
    valid_errors = [-row["score"] for row in records if row["valid_numeric"]]
    if valid_errors:
        summary["opd/valid_teacher_mae"] = mean(valid_errors)
    return summary

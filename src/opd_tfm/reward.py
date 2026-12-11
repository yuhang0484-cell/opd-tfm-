"""veRL's naive reward manager passes row and rollout metadata to compute_score."""

from functools import lru_cache

from opd_tfm.numeric import domain_for, finish, score
from opd_tfm.teacher import load_cache


@lru_cache(maxsize=8)
def _cache(cache_dir, expected_sha256):
    manifest, rows = load_cache(cache_dir)
    if manifest["predictions_sha256"] != expected_sha256:
        raise ValueError("Teacher cache version changed after the training export")
    return rows


def compute_score(data_source, solution_str, ground_truth, extra_info, *, cache_dir, cache_sha256):
    key = (extra_info["context_id"], extra_info["row_id"])
    row = _cache(cache_dir, cache_sha256)[key]
    if row["split"] != extra_info["split"] or row.get("dataset", data_source) != data_source:
        raise ValueError(f"Reward row does not match its cached split or dataset: {key}")
    domain = domain_for(data_source)
    result = finish(solution_str, extra_info["opd_stop_reason"], domain)
    return {
        "score": score(result, row["teacher_pred"], domain),
        "valid_numeric": float(result.display is not None),
        "numeric_prediction": result.display or "",
        "opd_finish_status": result.status,
        "completion_tokens": extra_info["opd_completion_tokens"],
    }

"""Cache frozen TabPFN V2 regression means for scheduled queries."""

from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import mean

from .artifacts import file_hash, new_artifact, read_json, read_rows, verify_hash, write_json, write_rows
from .data import QUERIES, load_prepared

CACHE_VERSION = "teacher-v4"
V2_CHECKPOINT = "tabpfn-v2-regressor.ckpt"
V2_CHECKPOINT_SHA256 = "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"


def require_v2_teacher(teacher):
    # Historical TabPFN V2 and synthetic caches recorded means before the statistic field was added.
    if teacher.get("kind") not in {"tabpfn-v2", "synthetic-linear"} or teacher.get("statistic", "mean") != "mean":
        raise ValueError("Training requires TabPFN V2 predictive means; rebuild the teacher cache and training export")


def feature_matrix(rows):
    return [[float(value) for value in row["features"]] for row in rows]


def synthetic_predictor(features, targets):
    """Fit a one-variable linear model for local pipeline checks."""
    xs = [row[0] for row in features]
    mx, my = mean(xs), mean(targets)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, targets)) / sum((x - mx) ** 2 for x in xs)
    return lambda rows: [my + slope * (row[0] - mx) for row in rows]


def teacher_predictor(dataset, checkpoint, device, seed):
    if checkpoint is None:
        if dataset != "synthetic":
            raise ValueError(f"{dataset} requires --checkpoint pointing to the official TabPFN V2 regression weights")
        def predict(features, targets, queries):
            return synthetic_predictor(features, targets)(queries)

        return {"kind": "synthetic-linear", "version": "1"}, predict

    checkpoint = Path(checkpoint).resolve(strict=True)
    checkpoint_hash = file_hash(checkpoint)
    if checkpoint_hash != V2_CHECKPOINT_SHA256:
        raise ValueError(f"Expected the official {V2_CHECKPOINT} SHA-256")

    import numpy as np
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    teacher = {
        "kind": "tabpfn-v2", "statistic": "mean", "package_version": version("tabpfn"),
        "scikit_learn_version": version("scikit-learn"), "checkpoint": V2_CHECKPOINT,
        "checkpoint_sha256": checkpoint_hash, "device": device,
    }
    model = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, model_path=checkpoint, device=device, random_state=seed,
    )

    def predict(features, targets, queries):
        model.fit(np.asarray(features), np.asarray(targets))
        return model.predict(np.asarray(queries), output_type="mean")

    return teacher, predict


def prediction_groups(data):
    requested = {}
    for split in QUERIES:
        for context, row, _ in data.examples(split):
            requested.setdefault(context["context_id"], {})[row["row_id"]] = (split, row)
    return requested


def build_cache(prepared, tier, destination, checkpoint, device, seed):
    data = load_prepared(prepared, tier)
    dataset = data.manifest["dataset"]
    teacher, predict = teacher_predictor(dataset, checkpoint, device, seed)
    with new_artifact(destination) as root:
        records = []
        for context_id, rows in prediction_groups(data).items():
            examples = data.contexts[context_id]["examples"]
            predictions = predict(feature_matrix(examples), [float(row["target"]) for row in examples],
                                  feature_matrix(row for _, row in rows.values()))
            for (split, row), value in zip(rows.values(), predictions, strict=True):
                value = float(value)
                if not isfinite(value):
                    raise ValueError(f"Non-finite prediction for {row['row_id']}")
                records.append({"context_id": context_id, "row_id": row["row_id"], "dataset": dataset,
                                "split": split, "teacher_pred": value})
        write_rows(root / "predictions.jsonl", records)
        meta = {
            "version": CACHE_VERSION, "teacher": teacher, "seed": seed,
            "prepared_sha256": file_hash(Path(prepared) / "manifest.json"),
            "dataset_sha256": data.manifest["dataset_sha256"],
            "predictions_sha256": file_hash(root / "predictions.jsonl"),
        }
        if data.schedule is None:
            meta["context_id"] = data.evaluation["val"]
        else:
            meta.update(context_ids=sorted(data.contexts), schedule_sha256=data.schedule["sha256"])
        write_json(root / "manifest.json", meta)


def load_cache(root):
    root = Path(root)
    meta = read_json(root / "manifest.json")
    require_v2_teacher(meta["teacher"])
    context_ids = set(meta["context_ids"] if "context_ids" in meta else [meta["context_id"]])
    records = read_rows(verify_hash(root, "predictions.jsonl", meta["predictions_sha256"]))
    cache = {}
    for record in records:
        key = (record["context_id"], record["row_id"])
        if key in cache or key[0] not in context_ids or not isfinite(record["teacher_pred"]):
            raise ValueError(f"Invalid cache key or prediction: {key}")
        cache[key] = record
    return meta, cache


def match_cache(prepared, data, cache_dir):
    meta, cache = load_cache(cache_dir)
    scope = ({"context_id": data.evaluation["val"]} if data.schedule is None else
             {"schedule_sha256": data.schedule["sha256"], "context_ids": sorted(data.contexts)})
    if (meta["prepared_sha256"] != file_hash(Path(prepared) / "manifest.json")
            or any(meta.get(key) != value for key, value in scope.items())):
        raise ValueError("Teacher cache does not match the prepared data and context schedule")
    dataset = data.manifest["dataset"]
    expected = {(context_id, row_id): (split, dataset) for context_id, group in prediction_groups(data).items()
                for row_id, (split, _) in group.items()}
    if expected != {key: (record["split"], record.get("dataset", dataset))
                    for key, record in cache.items()}:
        raise ValueError("Teacher cache does not cover exactly the prepared queries")
    return meta, cache

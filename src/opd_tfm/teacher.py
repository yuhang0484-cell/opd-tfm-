"""Freeze one teacher per context and cache full-precision query means."""

from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import mean

from .artifacts import file_hash, new_artifact, read_json, read_rows, verify_hash, write_json, write_rows
from .data import load_prepared

CACHE_VERSION = "teacher-v1"
V2_CHECKPOINT = "tabpfn-v2-regressor.ckpt"


def feature_matrix(rows):
    return [[float(value) for value in row["features"]] for row in rows]


def synthetic_predictor(features, targets):
    """Fit a one-variable linear model for local pipeline checks."""
    xs = [row[0] for row in features]
    mx, my = mean(xs), mean(targets)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, targets)) / sum((x - mx) ** 2 for x in xs)
    return lambda rows: [my + slope * (row[0] - mx) for row in rows]


def build_cache(prepared, tier, destination, checkpoint, device, seed):
    manifest, context, queries = load_prepared(prepared, tier)
    features = feature_matrix(context["examples"])
    targets = [float(row["target"]) for row in context["examples"]]
    if checkpoint is None:
        if manifest["dataset"] != "synthetic":
            raise ValueError("Concrete requires the local TabPFN V2 regression checkpoint")
        predict = synthetic_predictor(features, targets)
        teacher = {"kind": "synthetic-linear", "version": "1"}
    else:
        import numpy as np
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion

        checkpoint = Path(checkpoint).resolve(strict=True)
        if checkpoint.name != V2_CHECKPOINT:
            raise ValueError(f"Expected the official V2 checkpoint filename {V2_CHECKPOINT}")
        teacher = {"kind": "tabpfn-v2", "package_version": version("tabpfn"),
                   "checkpoint": checkpoint.name, "checkpoint_sha256": file_hash(checkpoint), "device": device}
        model = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2, model_path=checkpoint, device=device, random_state=seed,
        )
        model.fit(np.asarray(features), np.asarray(targets))

        def predict(rows):
            return model.predict(np.asarray(rows), output_type="mean")

    with new_artifact(destination) as root:
        records = []
        keyed_rows = [(split, row) for split, rows in queries.items() for row in rows]
        predictions = predict(feature_matrix(row for _, row in keyed_rows))
        for (split, row), value in zip(keyed_rows, predictions, strict=True):
            value = float(value)
            if not isfinite(value):
                raise ValueError(f"Non-finite prediction for {row['row_id']}")
            records.append({"context_id": context["context_id"], "row_id": row["row_id"],
                            "split": split, "teacher_pred": value})
        write_rows(root / "predictions.jsonl", records)
        write_json(root / "manifest.json", {
            "version": CACHE_VERSION, "teacher": teacher, "seed": seed,
            "context_id": context["context_id"], "prepared_sha256": file_hash(Path(prepared) / "manifest.json"),
            "dataset_sha256": manifest["dataset_sha256"], "predictions_sha256": file_hash(root / "predictions.jsonl"),
        })


def load_cache(root):
    root = Path(root)
    meta = read_json(root / "manifest.json")
    records = read_rows(verify_hash(root, "predictions.jsonl", meta["predictions_sha256"]))
    cache = {}
    for record in records:
        key = (record["context_id"], record["row_id"])
        if key in cache or key[0] != meta["context_id"] or not isfinite(record["teacher_pred"]):
            raise ValueError(f"Invalid cache key or prediction: {key}")
        cache[key] = record
    return meta, cache


def match_cache(prepared, context, queries, cache_dir):
    meta, cache = load_cache(cache_dir)
    if meta["context_id"] != context["context_id"] or meta["prepared_sha256"] != file_hash(
        Path(prepared) / "manifest.json"
    ):
        raise ValueError("Teacher cache does not match the prepared data and context")
    expected = {(context["context_id"], row["row_id"]): split
                for split, rows in queries.items() for row in rows}
    if expected != {key: record["split"] for key, record in cache.items()}:
        raise ValueError("Teacher cache does not cover exactly the prepared queries")
    return meta, cache

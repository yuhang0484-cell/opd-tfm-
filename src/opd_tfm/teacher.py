"""Cache frozen Kumo Tabular regression predictions for scheduled queries."""

from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import mean

from .artifacts import file_hash, new_artifact, read_json, read_rows, verify_hash, write_json, write_rows
from .data import QUERIES, load_prepared

CACHE_VERSION = "teacher-v3"
KUMO_REPOSITORY = "nvidia/Kumo-Tabular"
KUMO_REVISION = "v1.0.1"
KUMO_SIZE = "small"
KUMO_ESTIMATORS = 8
KUMO_QUANTILE = "q500"
QUERY_BATCH_SIZE = 256


def feature_matrix(rows):
    return [[float(value) for value in row["features"]] for row in rows]


def synthetic_predictor(features, targets):
    """Fit a one-variable linear model for local pipeline checks."""
    xs = [row[0] for row in features]
    mx, my = mean(xs), mean(targets)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, targets)) / sum((x - mx) ** 2 for x in xs)
    return lambda rows: [my + slope * (row[0] - mx) for row in rows]


def teacher_predictor(dataset, device, seed):
    if dataset == "synthetic":
        def predict(features, targets, queries):
            return synthetic_predictor(features, targets)(queries)

        return {"kind": "synthetic-linear", "version": "1"}, predict

    import sdm
    import torch
    from huggingface_hub import hf_hub_download

    if torch.device(device).type not in {"cpu", "cuda"}:
        raise ValueError("Generate Kumo teacher caches on CPU or NVIDIA CUDA")
    model = sdm.models.KumoTabular(task="regression", size=KUMO_SIZE, device=device)
    weight_name = f"{KUMO_SIZE}/regressor.pt"
    checkpoint = Path(hf_hub_download(KUMO_REPOSITORY, weight_name, revision=KUMO_REVISION, local_files_only=True))
    teacher = {
        "kind": "nvidia-kumo-tabular", "repo_id": KUMO_REPOSITORY, "revision": checkpoint.parents[1].name,
        "package_version": version("structured-data-models"), "torch_version": version("torch"),
        "checkpoint": weight_name, "checkpoint_sha256": file_hash(checkpoint), "size": KUMO_SIZE,
        "statistic": KUMO_QUANTILE, "num_estimators": KUMO_ESTIMATORS, "device": device,
    }

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32, device=device)

    def predict(features, targets, queries):
        try:
            model.fit(tensor(features), tensor(targets).unsqueeze(-1), num_estimators=KUMO_ESTIMATORS,
                      generator=torch.Generator(device=device).manual_seed(seed))
            values = []
            for start in range(0, len(queries), QUERY_BATCH_SIZE):
                quantiles = model.predict(tensor(queries[start:start + QUERY_BATCH_SIZE]))
                values.extend(quantiles[KUMO_QUANTILE].numerical.flatten().tolist())
            return values
        finally:
            model.clear()

    return teacher, predict


def prediction_groups(data):
    requested = {}
    for split in QUERIES:
        for context, row, _ in data.examples(split):
            dataset = row.get("dataset", data.manifest["dataset"])
            requested.setdefault((context["context_id"], dataset), {})[row["row_id"]] = (split, row)
    return requested


def build_cache(prepared, tier, destination, device, seed):
    data = load_prepared(prepared, tier)
    teacher, predict = teacher_predictor(data.manifest["dataset"], device, seed)
    with new_artifact(destination) as root:
        records = []
        for (context_id, dataset), rows in prediction_groups(data).items():
            context = data.contexts[context_id]
            table = context["tables"][dataset] if "tables" in context else context
            examples = table["examples"]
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
    expected = {(context_id, row_id): (split, dataset) for (context_id, dataset), group in prediction_groups(data).items()
                for row_id, (split, _) in group.items()}
    if expected != {key: (record["split"], record.get("dataset", data.manifest["dataset"]))
                    for key, record in cache.items()}:
        raise ValueError("Teacher cache does not cover exactly the prepared queries")
    return meta, cache

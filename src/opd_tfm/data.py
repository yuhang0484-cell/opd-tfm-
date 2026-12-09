"""Build duplicate-safe Concrete splits and nested, ordered shared contexts."""

import csv
import random
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .artifacts import file_hash, new_artifact, object_hash, read_json, read_rows, verify_hash, write_json, write_rows

SPLIT_VERSION = "grouped-v1"
QUERIES = ("adapt", "val", "test")
COUNTS = {"pool": 128, "adapt": 512, "val": 128, "test": 262}
CONCRETE_COLUMNS = ("cement", "slag", "ash", "water", "sp", "coarse", "fine", "age")
UCI_HEADER_PREFIXES = (
    "cement", "blast furnace slag", "fly ash", "water", "superplasticizer",
    "coarse aggregate", "fine aggregate", "age", "concrete compressive strength",
)


def number(value):
    try:
        parsed = Decimal(str(value).strip())
        if parsed.is_finite():
            return format(parsed, "f")
    except InvalidOperation:
        pass
    raise ValueError(f"Expected a finite decimal, got {value!r}")


def numeric_key(value):
    if Decimal(value).is_zero():
        return "0"
    return value.rstrip("0").rstrip(".") if "." in value else value


def concrete_table(path):
    if path.suffix.lower() == ".xls":
        import xlrd

        workbook = xlrd.open_workbook(path)
        sheet = workbook.sheet_by_index(0)
        table = [sheet.row_values(index) for index in range(sheet.nrows)]
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            table = list(csv.reader(stream))
    else:
        raise ValueError("Concrete input must be the UCI .xls or its CSV conversion")
    if len(table) != 1031:
        raise ValueError("Expected the UCI Concrete header and 1,030 data rows")
    header, *rows = table
    normalized = [str(value).strip().lower() for value in header]
    if normalized != [*CONCRETE_COLUMNS, "strength_mpa"] and (
        len(normalized) != 9
        or not all(value.startswith(prefix) for value, prefix in zip(normalized, UCI_HEADER_PREFIXES))
    ):
        raise ValueError("Unexpected Concrete column names or order")
    return rows


def synthetic_table(seed):
    rng = random.Random(seed)
    for index in range(sum(COUNTS.values())):
        x = (index - 515) / 20
        noise = rng.randint(-10, 10) / 10
        outlier = 35 if index % 127 == 0 else 0
        yield (x, noise, 2.1 * x + 0.5 * noise + outlier)


def split_rows(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(map(numeric_key, row["features"]))].append(row)
    ordered = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    splits = {name: [] for name in COUNTS}
    for group in ordered:
        split = max(COUNTS, key=lambda name: COUNTS[name] - len(splits[name]))
        splits[split].extend(group)
    for part in splits.values():
        rng.shuffle(part)
    return splits


def prepare(destination, source, split_seed, context_seed, synthetic_seed):
    if source is None:
        dataset, columns = "synthetic", ("x", "noise")
        raw = list(synthetic_table(synthetic_seed))
        source_hash = object_hash(raw)
    else:
        source = Path(source)
        dataset, columns = "uci-concrete-165", CONCRETE_COLUMNS
        raw = concrete_table(source)
        source_hash = file_hash(source)

    rows = []
    for index, record in enumerate(raw, 1):
        if len(record) != len(columns) + 1:
            raise ValueError(f"Invalid column count in row {index}")
        *features, target = map(number, record)
        rows.append({"row_id": f"{dataset}:{index:04d}", "features": features, "target": target})
    splits = split_rows(rows, split_seed)
    pool = splits["pool"]
    random.Random(context_seed).shuffle(pool)
    if len(pool) < 64 or any(not splits[name] for name in QUERIES):
        raise ValueError("Feature groups prevent building the required contexts and splits")

    with new_artifact(destination) as root:
        for name, examples in (("full", pool), ("64", pool[:64])):
            context = {"columns": columns, "examples": examples}
            context["context_id"] = object_hash(context)
            write_json(root / f"context/{name}.json", context)
        for split in QUERIES:
            part = splits[split]
            write_rows(root / f"queries/{split}.jsonl", (
                {"row_id": row["row_id"], "features": row["features"]} for row in part
            ))
            if split != "adapt":
                write_rows(root / f"truth/{split}.jsonl", (
                    {"row_id": row["row_id"], "true_target": row["target"]} for row in part
                ))
        write_json(root / "manifest.json", {
            "dataset": dataset, "dataset_sha256": source_hash, "version": SPLIT_VERSION,
            "split_seed": split_seed, "context_seed": context_seed,
            "synthetic_seed": synthetic_seed if source is None else None,
            "counts": {name: len(part) for name, part in splits.items()},
            "files": {str(path.relative_to(root)): file_hash(path)
                      for path in sorted(root.rglob("*")) if path.is_file()},
        })


def prepared_file(root, manifest, relative):
    return verify_hash(root, relative, manifest["files"][relative])


def load_prepared(root, tier):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    context = read_json(prepared_file(root, manifest, f"context/{tier}.json"))
    content = {key: context[key] for key in ("columns", "examples")}
    if object_hash(content) != context["context_id"]:
        raise ValueError("Invalid context_id")
    queries = {split: read_rows(prepared_file(root, manifest, f"queries/{split}.jsonl")) for split in QUERIES}
    return manifest, context, queries

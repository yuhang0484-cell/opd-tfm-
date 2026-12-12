"""Build duplicate-safe splits and a shared, ordered training schedule."""

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .artifacts import file_hash, new_artifact, object_hash, read_json, read_rows, verify_hash, write_json, write_rows

from .benchmarks import BENCHMARKS

SPLIT_VERSION = "grouped-v4"
RANDOM_CONTEXT_VERSIONS = {"grouped-v3", SPLIT_VERSION}
QUERIES = ("adapt", "val", "test")
COUNTS = {"train_pool": 300, "adapt": 280, "val": 100, "test_pool": 200, "test": 150}
BOSTON_COUNTS = {"train_pool": 150, "adapt": 90, "val": 48, "test_pool": 140, "test": 78}
TRAIN_CONTEXT_RANGE = (50, 150)
EVALUATION_CONTEXT_SIZE = 100
DEFAULT_TRAIN_ROUNDS = 50
MAX_BENCHMARK_ROWS = 2000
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


def feature_key(row):
    return tuple(map(numeric_key, row["features"]))


def split_rows(rows, seed, counts=COUNTS):
    groups = defaultdict(list)
    for row in rows:
        groups[feature_key(row)].append(row)
    ordered = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    splits = {name: [] for name in counts}
    for group in ordered:
        split = max(counts, key=lambda name: counts[name] - len(splits[name]))
        splits[split].extend(group)
    for part in splits.values():
        rng.shuffle(part)
    return splits


def normalize_records(dataset, columns, records, bounds=None):
    lower, upper = map(Decimal, bounds) if bounds is not None else (None, None)
    normalized = []
    for source_id, record in records:
        row_id = f"{dataset}:{source_id}"
        if len(record) != len(columns) + 1:
            raise ValueError(f"Invalid column count for {row_id}")
        *features, target = map(number, record)
        if lower is not None and not lower <= Decimal(target) <= upper:
            raise ValueError(f"Target outside [{lower}, {upper}] for {row_id}: {target}")
        normalized.append({"row_id": row_id, "features": features, "target": target})
    return normalized


def proportional_counts(size, weights):
    total = sum(weights.values())
    shares = {name: divmod(size * weight, total) for name, weight in weights.items()}
    counts = {name: count for name, (count, _) in shares.items()}
    remainder_order = sorted(shares, key=lambda name: shares[name][1], reverse=True)
    for name in remainder_order[:size - sum(counts.values())]:
        counts[name] += 1
    return counts


def benchmark_splits(dataset, rows, official_test, seed):
    weights = BOSTON_COUNTS if dataset == "boston-housing" else COUNTS
    selected = rows if official_test is None else [*official_test, *rows]
    if len(selected) > MAX_BENCHMARK_ROWS:
        selected = random.Random(seed).sample(selected, MAX_BENCHMARK_ROWS)
    if official_test is None:
        return split_rows(selected, seed, proportional_counts(len(selected), weights))

    # Preserve the publisher's holdout for sampled rows and their exact feature matches.
    test_keys = {feature_key(row) for row in official_test}
    train, held_out = [], []
    for row in selected:
        (held_out if feature_key(row) in test_keys else train).append(row)
    dev_counts = proportional_counts(len(train), {name: weights[name] for name in ("train_pool", "adapt", "val")})
    test_counts = proportional_counts(len(held_out), {name: weights[name] for name in ("test_pool", "test")})
    return {**split_rows(train, seed, dev_counts), **split_rows(held_out, seed, test_counts)}


def prepare(destination, source, split_seed, context_seed, synthetic_seed, *,
            context_size=None, rounds=DEFAULT_TRAIN_ROUNDS, queries_per_round=16, query_seed=47, dataset=None):
    sampling = {}
    if dataset is not None:
        if source is None:
            raise ValueError("A source file is required for the selected benchmark")
        benchmark = BENCHMARKS[dataset]
        source = Path(source)
        source_hash = file_hash(source)
        columns = benchmark.columns
        raw, raw_test = benchmark.read(source)
        rows = normalize_records(dataset, columns, raw, benchmark.bounds)
        test_rows = None if raw_test is None else normalize_records(dataset, columns, raw_test, benchmark.bounds)
        splits = benchmark_splits(dataset, rows, test_rows, split_seed)
        source_size = len(rows) + (len(test_rows) if test_rows is not None else 0)
        if source_size > MAX_BENCHMARK_ROWS:
            membership = sorted(row["row_id"] for part in splits.values() for row in part)
            sampling["sampling"] = {"source_rows": source_size, "selected_rows": len(membership),
                                    "seed": split_seed, "row_ids_sha256": object_hash(membership)}
    else:
        if source is None:
            dataset, columns = "synthetic", ("x", "noise")
            raw = list(synthetic_table(synthetic_seed))
            source_hash = object_hash(raw)
        else:
            source = Path(source)
            dataset, columns = "uci-concrete-165", CONCRETE_COLUMNS
            source_hash = file_hash(source)
            raw = concrete_table(source)
        rows = normalize_records(dataset, columns, ((f"{idx:04d}", row) for idx, row in enumerate(raw, 1)))
        splits = split_rows(rows, split_seed)
    train_pool = [row["row_id"] for row in splits["train_pool"]]
    test_pool = [row["row_id"] for row in splits["test_pool"]]
    evaluation_size = EVALUATION_CONTEXT_SIZE if context_size is None else context_size
    train_range = TRAIN_CONTEXT_RANGE if context_size is None else (context_size, context_size)
    if not TRAIN_CONTEXT_RANGE[0] <= train_range[0] <= train_range[1] <= len(train_pool):
        raise ValueError(f"Training context range {train_range} must fit the train pool "
                         f"({len(train_pool)} rows) with at least {TRAIN_CONTEXT_RANGE[0]} examples")
    if not 1 <= evaluation_size <= min(len(train_pool), len(test_pool)):
        raise ValueError(f"Evaluation context size {evaluation_size} must fit both example pools")
    if not 0 < queries_per_round <= len(splits["adapt"]) or rounds < 1:
        raise ValueError("Require positive rounds and a batch size within the adaptation split")
    if not splits["val"] or not splits["test"]:
        raise ValueError("Feature groups prevent building the required query splits")
    query_order = [row["row_id"] for row in splits["adapt"]]
    random.Random(query_seed).shuffle(query_order)
    context_rng = random.Random(context_seed)
    size_rng = random.Random(f"{dataset}:context-size:{context_seed}")

    def draw_examples(pool, size):
        return context_rng.sample(pool, len(pool))[:size]

    schedule = {
        "train_context_range": train_range, "evaluation_context_size": evaluation_size,
        "queries_per_round": queries_per_round, "query_seed": query_seed,
        "evaluation": {"val": draw_examples(train_pool, evaluation_size),
                       "test": draw_examples(test_pool, evaluation_size)},
        "rounds": [{
            "example_ids": draw_examples(train_pool, size_rng.randint(*train_range)),
            "query_ids": [query_order[i % len(query_order)]
                          for i in range(index * queries_per_round, (index + 1) * queries_per_round)],
        } for index in range(rounds)],
    }

    with new_artifact(destination) as root:
        for pool in ("train_pool", "test_pool"):
            write_rows(root / f"context/{pool}.jsonl", splits[pool])
        write_json(root / "schedule.json", schedule)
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
            "columns": columns,
            "split_seed": split_seed, "context_seed": context_seed,
            "synthetic_seed": synthetic_seed if dataset == "synthetic" else None,
            "counts": {name: len(part) for name, part in splits.items()},
            **sampling,
            "files": {str(path.relative_to(root)): file_hash(path)
                      for path in sorted(root.rglob("*")) if path.is_file()},
        })


def prepared_file(root, manifest, relative):
    return verify_hash(root, relative, manifest["files"][relative])


@dataclass
class PreparedData:
    manifest: dict
    tier: str
    queries: dict
    contexts: dict
    evaluation: dict
    rounds: list
    schedule: dict | None = None

    def examples(self, split):
        """Yield the ordered (context, query, round) inputs for a split."""
        if split == "adapt" and self.schedule is not None:
            queries = {row["row_id"]: row for row in self.queries[split]}
            for index, (context_id, ids) in enumerate(self.rounds, 1):
                for row_id in ids:
                    yield self.contexts[context_id], queries[row_id], index
        else:
            context = self.contexts[self.evaluation["val" if split == "adapt" else split]]
            for row in self.queries[split]:
                yield context, row, None


def load_prepared(root, tier=None):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    version = manifest["version"]
    if version not in {"grouped-v1", "grouped-v2", *RANDOM_CONTEXT_VERSIONS}:
        raise ValueError(f"Expected single-dataset prepared data, got version: {version}")
    queries = {split: read_rows(prepared_file(root, manifest, f"queries/{split}.jsonl")) for split in QUERIES}
    if version == "grouped-v1":
        tier = "full" if tier is None else tier
        if tier not in {"full", "64"}:
            raise ValueError("Legacy prepared data has only the full and 64 tiers")
        context = read_json(prepared_file(root, manifest, f"context/{tier}.json"))
        content = {key: context[key] for key in ("columns", "examples")}
        context_id = context["context_id"]
        if object_hash(content) != context_id:
            raise ValueError("Invalid context_id")
        return PreparedData(manifest, tier, queries, {context_id: context}, {"val": context_id, "test": context_id}, [])
    plan = read_json(prepared_file(root, manifest, "schedule.json"))
    if version in RANDOM_CONTEXT_VERSIONS:
        evaluation_size = plan["evaluation_context_size"]
        train_min, train_max = plan["train_context_range"]
    else:
        evaluation_size = train_min = train_max = plan["context_size"]
    if tier is not None and tier != str(evaluation_size):
        raise ValueError(f"Prepared schedule uses {evaluation_size} evaluation examples, not tier {tier}")
    pools = {name: {row["row_id"]: row for row in read_rows(prepared_file(root, manifest, f"context/{name}.jsonl"))}
             for name in ("train_pool", "test_pool")}
    contexts = {}

    def add_context(pool, ids, minimum, maximum):
        example_ids = set(ids)
        if not minimum <= len(ids) <= maximum or len(example_ids) != len(ids) or not example_ids <= pools[pool].keys():
            raise ValueError(f"Invalid ordered examples for {pool}")
        context = {"columns": manifest["columns"], "examples": [pools[pool][row_id] for row_id in ids]}
        context_id = object_hash(context)
        contexts[context_id] = dict(context, context_id=context_id)
        return context_id

    evaluation = {
        split: add_context(pool, plan["evaluation"][split], evaluation_size, evaluation_size)
        for split, pool in (("val", "train_pool"), ("test", "test_pool"))
    }
    adapt_ids = {row["row_id"] for row in queries["adapt"]}
    rounds = []
    for batch in plan["rounds"]:
        ids = batch["query_ids"]
        if len(ids) != plan["queries_per_round"] or len(set(ids)) != len(ids) or not set(ids) <= adapt_ids:
            raise ValueError("Invalid ordered adaptation queries in schedule")
        rounds.append((add_context("train_pool", batch["example_ids"], train_min, train_max), ids))
    if not rounds:
        raise ValueError("Prepared schedule has no training rounds")
    schedule = {"sha256": manifest["files"]["schedule.json"], "rounds": len(rounds),
                "queries_per_round": plan["queries_per_round"], "evaluation_contexts": evaluation}
    if version in RANDOM_CONTEXT_VERSIONS:
        schedule.update(train_context_range=[train_min, train_max], evaluation_context_size=evaluation_size)
    return PreparedData(manifest, str(evaluation_size), queries, contexts, evaluation, rounds, schedule)

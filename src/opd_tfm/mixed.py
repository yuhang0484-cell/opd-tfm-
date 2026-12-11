"""Compose six prepared regressions into one ordered, portable training plan."""

import random
from dataclasses import dataclass
from pathlib import Path
from shutil import copytree

from .artifacts import file_hash, new_artifact, object_hash, read_json, read_rows, verify_hash, write_json
from .benchmarks import BENCHMARKS
from .data import (
    EVALUATION_CONTEXT_SIZE, MIXED_SPLIT_VERSION, SPLIT_VERSION, TRAIN_CONTEXT_RANGE,
    load_prepared, prepared_file,
)

DATASETS = frozenset({"uci-concrete-165", *BENCHMARKS})
QUERY_BATCH_SIZES = (4, 16)


def training_pool(root, data):
    return read_rows(prepared_file(root, data.manifest, "context/train_pool.jsonl"))


def mixed_plan(sources, rounds, batch_size, context_seed, query_seed):
    if (rounds < 1 or batch_size not in QUERY_BATCH_SIZES
            or batch_size > min(len(data.queries["adapt"]) for _, data in sources.values())):
        raise ValueError("Round count and per-dataset query count must fit all six adaptation sets")
    datasets = sorted(sources)
    pools = {name: [row["row_id"] for row in training_pool(root, data)]
             for name, (root, data) in sources.items()}
    queries = {name: [row["row_id"] for row in data.queries["adapt"]]
               for name, (_, data) in sources.items()}
    for name in datasets:
        random.Random(f"{name}:mixed-query:{query_seed}").shuffle(queries[name])
    rng = random.Random(context_seed)
    batches = []
    for round_index in range(rounds):
        count = rng.randint(*TRAIN_CONTEXT_RANGE)
        base, remainder = divmod(count, len(datasets))
        extra = set(rng.sample(datasets, remainder))
        order = rng.sample(datasets, len(datasets))
        batches.append([{
            "dataset": name,
            "example_ids": rng.sample(pools[name], base + (name in extra)),
            "query_ids": [queries[name][index % len(queries[name])]
                          for index in range(round_index * batch_size, (round_index + 1) * batch_size)],
        } for name in order])
    return {"context_seed": context_seed, "query_seed": query_seed, "queries_per_dataset": batch_size,
            "rounds": batches}


def prepare_mixed(paths, destination, rounds, queries_per_dataset, context_seed, query_seed):
    sources = {}
    for item in paths:
        path = Path(item)
        meta = read_json(path / "manifest.json")
        name = meta["dataset"]
        if meta["version"] != SPLIT_VERSION or name in sources:
            raise ValueError("Mixed training requires one newly prepared full split per real dataset")
        sources[name] = path, load_prepared(path, str(EVALUATION_CONTEXT_SIZE))
    if sources.keys() != DATASETS:
        raise ValueError(f"Expected these six datasets: {', '.join(sorted(DATASETS))}")
    plan = mixed_plan(sources, rounds, queries_per_dataset, context_seed, query_seed)
    with new_artifact(destination) as out:
        files = {}
        for name, (path, _) in sources.items():
            member = Path("datasets") / name
            copytree(path, out / member)
            manifest = str(member / "manifest.json")
            files[manifest] = file_hash(out / manifest)
        write_json(out / "schedule.json", plan)
        files["schedule.json"] = file_hash(out / "schedule.json")
        write_json(out / "manifest.json", {
            "dataset": "mixed", "version": MIXED_SPLIT_VERSION, "datasets": sorted(sources), "files": files,
            "dataset_sha256": object_hash({name: data.manifest["dataset_sha256"] for name, (_, data) in sources.items()}),
            "counts": {split: sum(data.manifest["counts"][split] for _, data in sources.values())
                       for split in next(iter(sources.values()))[1].manifest["counts"]},
        })
        load_prepared(out)


@dataclass
class MixedData:
    manifest: dict
    tier: str
    contexts: dict
    schedule: dict
    sources: dict
    training: list

    def examples(self, split):
        if split == "adapt":
            yield from self.training
        else:
            for name, (_, data) in self.sources.items():
                for context, query, _ in data.examples(split):
                    yield context, {**query, "dataset": name}, None


def load_mixed(root, manifest, tier):
    if tier not in {None, str(EVALUATION_CONTEXT_SIZE)}:
        raise ValueError("Mixed training uses 100 evaluation examples per dataset")
    if set(manifest["datasets"]) != DATASETS or len(manifest["datasets"]) != len(DATASETS):
        raise ValueError("Invalid mixed dataset membership")
    sources, contexts, evaluation = {}, {}, {}
    for name in sorted(DATASETS):
        path = root / "datasets" / name
        relative = str(path.relative_to(root) / "manifest.json")
        verify_hash(root, relative, manifest["files"][relative])
        data = load_prepared(path, str(EVALUATION_CONTEXT_SIZE))
        if data.manifest["dataset"] != name or data.manifest["version"] != SPLIT_VERSION:
            raise ValueError(f"Invalid full split for {name}")
        sources[name] = path, data
        for split, context_id in data.evaluation.items():
            evaluation[f"{name}:{split}"] = context_id
            contexts[context_id] = data.contexts[context_id]

    plan = read_json(prepared_file(root, manifest, "schedule.json"))
    batch_size = plan["queries_per_dataset"]
    if not plan["rounds"] or batch_size not in QUERY_BATCH_SIZES:
        raise ValueError("Invalid mixed schedule size")
    pools = {name: {row["row_id"]: row for row in training_pool(path, data)}
             for name, (path, data) in sources.items()}
    queries = {name: {row["row_id"]: {**row, "dataset": name} for row in data.queries["adapt"]}
               for name, (_, data) in sources.items()}
    training = []
    for index, batches in enumerate(plan["rounds"], 1):
        if len(batches) != len(DATASETS) or {batch["dataset"] for batch in batches} != DATASETS:
            raise ValueError(f"Mixed round {index} must include each dataset once")
        sizes = [len(batch["example_ids"]) for batch in batches]
        if not TRAIN_CONTEXT_RANGE[0] <= sum(sizes) <= TRAIN_CONTEXT_RANGE[1] or max(sizes) - min(sizes) > 1:
            raise ValueError(f"Mixed round {index} has an invalid context allocation")
        tables = {}
        for batch in batches:
            name = batch["dataset"]
            example_ids, query_ids = set(batch["example_ids"]), set(batch["query_ids"])
            if (len(example_ids) != len(batch["example_ids"]) or not example_ids <= pools[name].keys()
                    or len(query_ids) != len(batch["query_ids"]) or len(query_ids) != batch_size
                    or not query_ids <= queries[name].keys()):
                raise ValueError(f"Mixed round {index} contains invalid example or query IDs for {name}")
            tables[name] = {"columns": sources[name][1].manifest["columns"],
                            "examples": [pools[name][row_id] for row_id in batch["example_ids"]]}
        context_id = object_hash({"tables": tables})
        context = contexts.setdefault(context_id, {"context_id": context_id, "tables": tables})
        for batch in batches:
            training.extend((context, queries[batch["dataset"]][row_id], index) for row_id in batch["query_ids"])
    schedule = {
        "sha256": manifest["files"]["schedule.json"], "rounds": len(plan["rounds"]),
        "queries_per_round": batch_size * len(DATASETS), "queries_per_dataset": batch_size,
        "batches_per_round": len(DATASETS), "evaluation_contexts": evaluation,
        "evaluation_context_size": EVALUATION_CONTEXT_SIZE, "train_context_range": list(TRAIN_CONTEXT_RANGE),
    }
    return MixedData(manifest, str(EVALUATION_CONTEXT_SIZE), contexts, schedule, sources, training)

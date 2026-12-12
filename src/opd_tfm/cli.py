"""Experiment command line."""

import argparse
from pathlib import Path

from .benchmarks import BENCHMARKS
from .data import DEFAULT_TRAIN_ROUNDS, EVALUATION_CONTEXT_SIZE, TRAIN_CONTEXT_RANGE, prepare
from .teacher import build_cache


def main():
    parser = argparse.ArgumentParser(prog="opd")
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("prepare", help="prepare immutable splits and a shared context schedule")
    source = data.add_mutually_exclusive_group(required=True)
    source.add_argument("--concrete", type=Path)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--dataset", choices=tuple(BENCHMARKS), help="select a public benchmark")
    data.add_argument("--input", type=Path, help="raw source file for --dataset")
    data.add_argument("--out", type=Path, required=True)
    data.add_argument("--split-seed", type=int, default=42)
    data.add_argument("--context-seed", type=int, default=43)
    data.add_argument("--synthetic-seed", type=int, default=44)
    data.add_argument("--query-seed", type=int, default=47)
    data.add_argument("--context-size", type=int, help=(
        "set a fixed context size for training and evaluation; defaults to "
        f"{TRAIN_CONTEXT_RANGE[0]}–{TRAIN_CONTEXT_RANGE[1]} per training round "
        f"and {EVALUATION_CONTEXT_SIZE} for evaluation"
    ))
    data.add_argument("--rounds", type=int, default=DEFAULT_TRAIN_ROUNDS,
                      help="number of training context rounds (default: %(default)s)")
    data.add_argument("--queries-per-round", type=int, default=16)

    teacher = commands.add_parser("cache", help="cache frozen TabPFN V2 predictive means")
    teacher.add_argument("--prepared", type=Path, required=True)
    teacher.add_argument("--tier", help="evaluation context size (inferred from the schedule), or legacy full/64")
    teacher.add_argument("--out", type=Path, required=True)
    teacher.add_argument("--checkpoint", type=Path, help="local official TabPFN V2 regression weights")
    teacher.add_argument("--device", default="cpu")
    teacher.add_argument("--seed", type=int, default=45)

    lengths = commands.add_parser("lengths", help="scan scheduled prompts without using query labels")
    for name in ("prepared", "model", "out"):
        lengths.add_argument(f"--{name}", type=Path, required=True)

    export = commands.add_parser("export", help="scan prompt lengths and export matched veRL datasets")
    add_artifact_args(export)
    export.add_argument("--model", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--max-prompt-length", type=int)

    training = commands.add_parser("train", help="run the pinned veRL SFT or GRPO trainer")
    training.add_argument("--method", choices=("sft", "grpo"), required=True)
    training.add_argument("--profile", choices=("smoke", "main", "no-std", "k8"))
    training.add_argument("--mode", choices=("full", "lora"), default="full")
    for name in ("data", "model", "verl", "out"):
        training.add_argument(f"--{name}", type=Path, required=True)
    training.add_argument("--cache", type=Path)
    training.add_argument("--gpus", type=int, required=True)
    training.add_argument("--steps", type=int, required=True, help="number of prepared context rounds")
    training.add_argument("--seed", type=int, default=46)
    training.add_argument("--save-every", type=int, default=10)
    training.add_argument("--lr", type=float)
    training.add_argument("--temperature", type=float, default=0.7)
    training.add_argument("--rollouts-per-query", type=int, help="override the GRPO candidate count without changing query batches")
    training.add_argument("--rollout-memory", type=float, default=0.5,
                          help="vLLM fraction of GPU memory")
    training.add_argument("--max-num-seqs", type=int, default=16)
    training.add_argument("--resume", action="store_true")
    preview = training.add_mutually_exclusive_group()
    preview.add_argument("--print-command", action="store_true")
    preview.add_argument("--print-budget", action="store_true", help="report optimizer updates, rollout volume and query coverage")

    checkpoint = commands.add_parser("checkpoint", help="export a saved checkpoint for evaluation")
    for name in ("run", "verl", "out"):
        checkpoint.add_argument(f"--{name}", type=Path, required=True)
    checkpoint.add_argument("--step", type=int, required=True)

    eval_parser = commands.add_parser("evaluate", help="score one baseline or greedy student on held-out rows")
    add_artifact_args(eval_parser)
    eval_parser.add_argument("--method", choices=("median", "teacher", "base", "sft", "grpo"), required=True)
    eval_parser.add_argument("--split", choices=("val", "test"), required=True)
    eval_parser.add_argument("--model", type=Path)
    eval_parser.add_argument("--checkpoint", type=Path)
    eval_parser.add_argument("--device", default="cuda:0")
    eval_parser.add_argument("--out", type=Path, required=True)

    diagnosis = commands.add_parser("diagnose", help="sample validation candidates without updating weights")
    add_artifact_args(diagnosis)
    diagnosis.add_argument("--model", type=Path, required=True)
    diagnosis.add_argument("--temperature", type=float, required=True)
    diagnosis.add_argument("--samples", type=int, default=4)
    diagnosis.add_argument("--max-rows", type=int, help="sample this many fixed validation rows for each temperature and K")
    diagnosis.add_argument("--seed", type=int, default=46)
    diagnosis.add_argument("--device", default="cuda:0")
    diagnosis.add_argument("--out", type=Path, required=True)

    comparison = commands.add_parser("compare", help="compare two evaluations on the same rows")
    for name in ("reference", "candidate", "out"):
        comparison.add_argument(f"--{name}", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "prepare":
        if (args.dataset is None) != (args.input is None):
            data.error("--dataset and --input must be used together")
        prepare(args.out, args.concrete if args.dataset is None else args.input,
                args.split_seed, args.context_seed, args.synthetic_seed,
                context_size=args.context_size, rounds=args.rounds, queries_per_round=args.queries_per_round,
                query_seed=args.query_seed, dataset=args.dataset)
    elif args.command == "cache":
        build_cache(args.prepared, args.tier, args.out, args.checkpoint, args.device, args.seed)
    elif args.command == "lengths":
        from .export import scan_lengths

        scan_lengths(args.prepared, args.model, args.out)
    elif args.command == "export":
        from .export import export_training

        export_training(args.prepared, args.tier, args.cache, args.model, args.out, args.max_prompt_length)
    elif args.command == "train":
        from .train import train

        train(args)

    elif args.command == "checkpoint":
        from .checkpoint import export_checkpoint

        export_checkpoint(args.run, args.step, args.verl, args.out)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(args)
    elif args.command == "diagnose":
        from .evaluate import diagnose

        diagnose(args)
    elif args.command == "compare":
        from .evaluate import compare

        compare(args.reference, args.candidate, args.out)


def add_artifact_args(command):
    command.add_argument("--prepared", type=Path, required=True)
    command.add_argument("--tier", help="evaluation context size (inferred from the schedule), or legacy full/64")
    command.add_argument("--cache", type=Path, required=True)

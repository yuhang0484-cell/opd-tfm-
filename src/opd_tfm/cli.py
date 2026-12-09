"""Experiment command line."""

import argparse
from pathlib import Path

from .data import prepare
from .teacher import build_cache


def main():
    parser = argparse.ArgumentParser(prog="opd")
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("prepare", help="prepare immutable splits and nested contexts")
    source = data.add_mutually_exclusive_group(required=True)
    source.add_argument("--concrete", type=Path)
    source.add_argument("--synthetic", action="store_true")
    data.add_argument("--out", type=Path, required=True)
    data.add_argument("--split-seed", type=int, default=42)
    data.add_argument("--context-seed", type=int, default=43)
    data.add_argument("--synthetic-seed", type=int, default=44)

    teacher = commands.add_parser("cache", help="fit the frozen teacher on one context and cache means")
    teacher.add_argument("--prepared", type=Path, required=True)
    teacher.add_argument("--tier", choices=("full", "64"), required=True)
    teacher.add_argument("--out", type=Path, required=True)
    teacher.add_argument("--checkpoint", type=Path)
    teacher.add_argument("--device", default="cpu")
    teacher.add_argument("--seed", type=int, default=45)

    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out, args.concrete, args.split_seed, args.context_seed, args.synthetic_seed)
    elif args.command == "cache":
        build_cache(args.prepared, args.tier, args.out, args.checkpoint, args.device, args.seed)

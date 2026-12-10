"""Command line tools for dataset curation and the Phase 2 baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from plannerrl.constants import SPLIT_NAMES
from plannerrl.curation import curate_scenarios
from plannerrl.generator import generate_dataset
from plannerrl.io_util import read_jsonl, write_dataset, write_jsonl


def build_dataset(num_per_type: int = 20, dataset_seed: int = 0, split_seed: int = 0):
    """Generate a seeded dataset and curate it into train/val/test splits."""
    raw = generate_dataset(num_per_type=num_per_type, seed=dataset_seed)
    return curate_scenarios(
        raw,
        split_seed=split_seed,
        dataset_seed=dataset_seed,
        num_per_type_requested=num_per_type,
    )


def format_summary(summary: dict) -> str:
    """Short human-readable counts for the command line."""
    type_counts = ", ".join(f"{name}={count}" for name, count in summary["counts_by_type"].items())
    split_counts = ", ".join(f"{name}={count}" for name, count in summary["counts_by_split"].items())
    difficulty = ", ".join(f"{name}={count}" for name, count in summary["counts_by_difficulty"].items())
    return "\n".join(
        [
            (
                f"curated {summary['num_curated']} of {summary['num_raw']} "
                f"(dropped invalid {summary['num_dropped_invalid']}, "
                f"duplicates {summary['num_dropped_duplicate']})"
            ),
            f"by type: {type_counts}",
            f"by difficulty: {difficulty}",
            f"by split: {split_counts}",
        ]
    )


def _infer_dataset_seed(scenarios: list[dict]) -> int | None:
    for scenario in scenarios:
        metadata = scenario.get("metadata") if isinstance(scenario, dict) else None
        if isinstance(metadata, dict) and isinstance(metadata.get("dataset_seed"), int) and not isinstance(
            metadata.get("dataset_seed"), bool
        ):
            return metadata["dataset_seed"]
    return None


def _require_file(parser: argparse.ArgumentParser, path: Path, label: str) -> None:
    if not path.is_file():
        parser.error(f"{label} not found: {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="plannerrl",
        description="PlannerRL Lab scenario dataset, baseline training, and evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="Write raw unlabeled scenarios as JSONL.")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--num-per-type", type=int, default=20)
    generate.add_argument("--out", type=Path, required=True)

    curate = sub.add_parser("curate", help="Validate, label, dedupe, and split a raw JSONL file.")
    curate.add_argument("--raw", type=Path, required=True)
    curate.add_argument("--out", type=Path, required=True)
    curate.add_argument("--split-seed", type=int, default=0)
    curate.add_argument("--dataset-seed", type=int, default=None)
    curate.add_argument("--num-per-type", type=int, default=None)

    build = sub.add_parser("build", help="Generate and curate a dataset in one step.")
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--split-seed", type=int, default=0)
    build.add_argument("--num-per-type", type=int, default=20)
    build.add_argument("--out", type=Path, default=Path("data/curated"))

    train = sub.add_parser("train", help="Train the scenario-type baseline and write metrics.")
    train.add_argument("--train", type=Path, default=Path("data/curated/train.jsonl"))
    train.add_argument("--val", type=Path, default=Path("data/curated/val.jsonl"))
    train.add_argument("--test", type=Path, default=Path("data/curated/test.jsonl"))
    train.add_argument("--out", type=Path, default=Path("artifacts/baseline"))
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--epochs", type=int, default=80)
    train.add_argument("--lr", type=float, default=1e-2)
    train.add_argument("--hidden", type=int, default=64)
    train.add_argument("--batch-size", type=int, default=16)

    evaluate = sub.add_parser("evaluate", help="Score a saved baseline checkpoint on a split.")
    evaluate.add_argument("--checkpoint", type=Path, default=Path("artifacts/baseline/model.pt"))
    evaluate.add_argument("--split", type=Path, default=Path("data/curated/test.jsonl"))

    export_cpp = sub.add_parser("export-cpp", help="Export baseline weights as JSON for the C++ harness.")
    export_cpp.add_argument("--checkpoint", type=Path, default=Path("artifacts/baseline/model.pt"))
    export_cpp.add_argument("--out", type=Path, default=Path("artifacts/baseline/weights.json"))

    args = parser.parse_args(argv)
    if args.command == "generate":
        scenarios = generate_dataset(num_per_type=args.num_per_type, seed=args.seed)
        write_jsonl(args.out, scenarios)
        print(f"wrote {len(scenarios)} scenarios to {args.out}")
        return

    if args.command == "curate":
        if not args.raw.is_file():
            parser.error(f"raw dataset not found: {args.raw}")
        raw = read_jsonl(args.raw)
        dataset_seed = args.dataset_seed if args.dataset_seed is not None else _infer_dataset_seed(raw)
        result = curate_scenarios(
            raw,
            split_seed=args.split_seed,
            dataset_seed=dataset_seed,
            num_per_type_requested=args.num_per_type,
        )
        write_dataset(result, args.out)
        print(format_summary(result.summary))
        print(f"wrote splits to {args.out}")
        return

    if args.command == "build":
        result = build_dataset(
            num_per_type=args.num_per_type,
            dataset_seed=args.seed,
            split_seed=args.split_seed,
        )
        write_dataset(result, args.out)
        print(format_summary(result.summary))
        print(f"wrote splits to {args.out}")
        for name in SPLIT_NAMES:
            print(f"  {name}: {len(result.splits[name])} -> {args.out / f'{name}.jsonl'}")
        print(json.dumps(result.summary, indent=2, sort_keys=True))
        return

    if args.command == "train":
        from plannerrl.baseline import format_report, train_and_write
        from plannerrl.io_util import read_jsonl as _read_jsonl

        _require_file(parser, args.train, "train split")
        _require_file(parser, args.test, "test split")
        val_scenarios = None
        val_split = None
        if args.val is not None:
            _require_file(parser, args.val, "val split")
            val_scenarios = _read_jsonl(args.val)
            val_split = args.val.as_posix()
        payload = train_and_write(
            _read_jsonl(args.train),
            _read_jsonl(args.test),
            args.out,
            val_scenarios=val_scenarios,
            train_split=args.train.as_posix(),
            val_split=val_split,
            test_split=args.test.as_posix(),
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            hidden=args.hidden,
            batch_size=args.batch_size,
        )
        print(format_report("train", payload["train"]))
        if payload["val"] is not None:
            print(format_report("val", payload["val"]))
        print(format_report("test", payload["test"]))
        print(f"wrote {args.out / 'model.pt'}")
        print(f"wrote {args.out / 'metrics.json'}")
        return

    if args.command == "evaluate":
        from plannerrl.baseline import evaluate as evaluate_split
        from plannerrl.baseline import format_report, load_baseline
        from plannerrl.io_util import read_jsonl as _read_jsonl

        _require_file(parser, args.checkpoint, "checkpoint")
        _require_file(parser, args.split, "split")
        fitted = load_baseline(args.checkpoint)
        report = evaluate_split(fitted, _read_jsonl(args.split))
        print(format_report(args.split.name, report))
        return

    if args.command == "export-cpp":
        from plannerrl.baseline import export_cpp_weights, load_baseline

        _require_file(parser, args.checkpoint, "checkpoint")
        export_cpp_weights(load_baseline(args.checkpoint), args.out)
        print(f"wrote {args.out}")
        return

    parser.error(f"unknown command {args.command}")

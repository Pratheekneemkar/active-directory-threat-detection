"""Command-line entry points for repeatable lab experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .dataset import prepare_dataset
from .modeling import predict_features, train_models


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Defensive Active Directory telemetry ML lab")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare deduplicated, fixed-window features")
    prepare.add_argument("--telemetry", type=Path, default=Path("ADLab-Telemetry"))
    prepare.add_argument("--manifest", type=Path, default=Path("config/lab_manifest.json"))
    prepare.add_argument("--window-seconds", type=float, default=5.)
    prepare.add_argument("--include-events", action="store_true")
    prepare.add_argument("--keep-management", action="store_true")
    prepare.add_argument("--output", type=Path, default=Path("data/processed/windows.csv"))
    prepare.add_argument("--report", type=Path, default=Path("reports/data_quality.json"))
    train = commands.add_parser("train", help="Validate candidates and evaluate the selected model")
    train.add_argument("--features", type=Path, default=Path("data/processed/windows.csv"))
    train.add_argument("--task", choices=("binary", "multiclass"), default="binary")
    train.add_argument("--output", type=Path, default=Path("artifacts/binary"))
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--gap-windows", type=int, default=1)
    predict = commands.add_parser("predict", help="Score prepared windows using a trusted local model")
    predict.add_argument("--features", type=Path, required=True)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--output", type=Path, default=Path("artifacts/predictions.csv"))
    args = parser.parse_args(argv)
    if args.command == "prepare":
        data, audit = prepare_dataset(
            args.telemetry, args.manifest, args.window_seconds,
            not args.keep_management, args.include_events,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(args.output, index=False)
        _json(args.report, audit)
        print(f"Prepared {len(data)} windows with {audit['feature_count']} features: {args.output}")
    elif args.command == "train":
        data = pd.read_csv(args.features)
        report = train_models(data, args.output, args.task, args.seed, args.gap_windows)
        print(f"Selected {report['selected_model']}; test macro F1={report['test']['macro_f1']:.4f}")
        print(report["limitation"])
    else:
        output = predict_features(pd.read_csv(args.features), args.model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(args.output, index=False)
        print(f"Scored {len(output)} windows: {args.output}")

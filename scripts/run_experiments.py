"""Reproduce predeclared packet/fusion comparisons and aggregate-only reports."""

import argparse
import json
from pathlib import Path
import shutil

from adlab_ml.dataset import prepare_dataset
from adlab_ml.modeling import train_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-events", action="store_true")
    parser.add_argument("--telemetry", type=Path, default=Path("ADLab-Telemetry"))
    parser.add_argument("--manifest", type=Path, default=Path("config/lab_manifest.json"))
    args = parser.parse_args()
    data, audit = prepare_dataset(args.telemetry, args.manifest, include_events=args.include_events)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    data.to_csv("data/processed/windows.csv", index=False)
    Path("reports/data_quality.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    packet = data.drop(columns=[column for column in data if column.startswith("f_evtx_")])
    packet.to_csv("data/processed/packet_windows.csv", index=False)
    modalities = [("packet", packet)]
    if args.include_events:
        modalities.append(("fusion", data))
    results = []
    for modality, features in modalities:
        for task in ("binary", "multiclass"):
            name = f"{modality}_{task}"
            output = Path("artifacts") / name
            report = train_models(features, output, task=task)
            results.append((name, report))
            published = Path("reports") / name
            published.mkdir(exist_ok=True)
            for filename in ("metrics.json", "validation_leaderboard.csv", "feature_importance.csv", "model_card.md"):
                shutil.copy2(output / filename, published / filename)
            print(f"{name}: {report['selected_model']}, test macro F1 {report['test']['macro_f1']:.4f}", flush=True)
    lines = [
        "# Exploratory lab results", "",
        "These measurements distinguish weakly labelled capture periods. The same capture sessions appear in training, validation and testing; they do not measure generalization to new recordings or production attacks.", "",
        "Five-second complete windows; exact packet-byte deduplication within 100 microseconds; RDP/SSH excluded; seed 42; per-session chronological 60/20/20 split with one purged window after each boundary. All modalities and tasks use the same window boundaries and partitions.", "",
        "| Experiment | Selected model | Validation macro F1 | Test macro F1 | Test balanced accuracy | Binary false-positive rate |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, report in results:
        m = report["test"]
        fpr = f"{m['false_positive_rate']:.4f}" if "false_positive_rate" in m else "N/A"
        lines.append(f"| [{name}]({name}/metrics.json) | {report['selected_model']} | {report['selection_score']:.4f} | {m['macro_f1']:.4f} | {m['balanced_accuracy']:.4f} | {fpr} |")
    lines += [
        "", "Each selected configuration is refitted on train plus validation before its single test evaluation. Candidate selection uses validation macro F1 only. The table reports every predeclared modality/task; the test set is not used to choose a modality or tune features.", "",
        "Validation leaderboards include a majority-class dummy. Test confusion matrices, class supports, exact feature names and package versions are in the linked metrics. Models and per-window predictions remain under ignored `artifacts/` locally.", "",
        "The benign capture alone has truncated packets, background activity may dominate, and there is only one run per scenario. Probability outputs are uncalibrated. A low lab false-positive rate has little evidential value with one benign recording. See [methodology](../docs/methodology.md) for the next independent-session study.", "",
    ]
    Path("reports/results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

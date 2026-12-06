# Active Directory Threat Detection

Defensive machine learning for an Active Directory lab hosted on Azure: prepare network and Windows event telemetry, compare reproducible classifiers, and measure their limits.

The project contains **60,284 packet observations across eight captures**: one benign baseline and seven attack scenarios. Packet-byte deduplication removes **30,138 repeated observations**, leaving **30,146 packets** before management filtering. Five-second aggregation produces **537 complete windows**. The source captures and exported logs remain local.

**These are exploratory lab results.** Labels identify capture periods, including their background traffic. There is only one recording per scenario and one benign recording. The current temporal evaluation cannot establish detection accuracy on new sessions or production traffic. See [methodology](docs/methodology.md) and [measured results](reports/results.md).

## Pipeline

```mermaid
flowchart LR
    A[Packet CSV and PCAPNG] --> B[Validate and deduplicate]
    B --> C[Exclude RDP and SSH]
    C --> D[Complete five-second windows]
    E[Optional cumulative EVTX exports] --> F[Verify and clip to capture windows]
    F --> D
    D --> G[Purged chronological train / validation / test]
    G --> H[Validate baseline candidates]
    H --> I[Refit selected configuration and evaluate once]
    I --> J[Local model and aggregate reports]
```

Features describe traffic volumes, packet sizes, timing, TCP flags, protocol use and optional fixed event-ID counts. IP/MAC addresses, query names, ephemeral port identities, absolute timestamps, experiment IDs and label fields never enter a classifier. Counts of distinct addresses and names are retained as behavioral features.

## Quick start

Python 3.11+ is supported. Run commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[events]'
python -m unittest discover -s tests -v
```

On Windows, create the environment with `py -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. Use double quotes around `".[events]"` if your shell requires them.

Place the original telemetry folder here (it is ignored by Git):

```text
ADLab-Telemetry/
  packet_csv/                 B01.csv, R01.csv ... E01.csv
  Captures/                   B01.pcapng, R01.pcapng, R02.pcapng, R03.pcapng
    P01/P01.pcapng
    P02/P02.pcapng
    P03/P03.pcapng
    E01/E01.pcapng
  Exports/<experiment>/       Security.evtx, Sysmon-Operational.evtx,
                              PowerShell-Operational.evtx
```

[The manifest](config/lab_manifest.json) records the input paths and scenario labels. UTF-16 Windows exports and UTF-8 CSVs are supported. The merged CSV is deliberately excluded because it duplicates the per-run inputs. R04 has only ETL and is excluded.

Each CSV must be exported from its exact paired PCAPNG. Frame sequence checks verify coverage; they cannot prove that an unrelated capture with the same packet count contains the same traffic. The included inputs were independently reconciled, and source hashes are recorded in the quality audit.

Run all packet and fusion experiments, including summary report generation:

```bash
python scripts/run_experiments.py --include-events
```

For a packet-only run, omit `--include-events`; EVTX parsing is optional. Preparation and training can also be run separately:

```bash
adlab prepare --include-events
adlab train --features data/processed/windows.csv --task binary --output artifacts/binary
adlab train --features data/processed/windows.csv --task multiclass --output artifacts/multiclass
adlab predict --features data/processed/windows.csv --model artifacts/binary/model.joblib --output artifacts/predictions.csv
```

`python -m adlab_ml` provides the same CLI if the executable is not on your PATH. The prediction command scores prepared windows; scoring this training dataset is a smoke check, not an additional independent evaluation.

## Models and evaluation

Seven fixed candidates compare a majority baseline, two class-weighted logistic regressions, two Random Forests and two Extra Trees configurations. Preprocessing fits on training data inside each pipeline. Validation macro F1 selects a configuration; the selected model then fits training plus validation and is evaluated once on the remaining test windows. Tree models use 160 trees and at most two worker threads.

Every capture is split chronologically at 60% and 80%, with one window purged after each boundary. The same capture therefore contributes to all partitions. This is an explicit diagnostic protocol until repeated sessions exist. Reports include macro F1, balanced accuracy, per-class support, confusion matrices and binary false-positive rate. Validation leaderboards include the dummy baseline so class imbalance remains visible.

Generated files:

| Location | Contents |
| --- | --- |
| `data/processed/` | Local feature tables, including metadata for splitting |
| `artifacts/<experiment>/` | Trusted local model, metrics, predictions, split assignments and model card |
| `reports/` | Published aggregate quality audit, experiment metrics, leaderboards and results |
| `tests/` | Synthetic tests for ingestion, deduplication, event integrity and evaluation boundaries |
| `pentesting/` | Existing lab scenario documentation and screenshots |

Run versions are recorded in each metrics JSON. [requirements-reproduction.txt](requirements-reproduction.txt) records the direct and relevant transitive package versions used for the included run. It is a run snapshot; `pyproject.toml` defines the supported dependency ranges.

## Data quality and next collection

B01 alone contains truncated packet observations, management and background web traffic are prominent, decoded AD protocol fields are sparse, and cumulative Windows exports contain events outside individual captures. The pipeline removes duplicate observations, excludes management ports by default, retains empty complete windows, clips event counts to the actual retained intervals and rejects corrupt inputs. These steps reduce avoidable artifacts; they cannot repair missing ground truth.

Collect repeated benign and attack sessions across multiple days with identical packet capture settings, varied normal authentication and administration, matched benign controls, and verified action start/stop markers. Then hold out entire sessions and environments. The current data does not justify production deployment or automated response.

Raw captures, packet tables, EVTX/ETL files, the source lab guide, model binaries and per-window outputs are excluded from uploads. The original repository's MIT license and lab history are retained.

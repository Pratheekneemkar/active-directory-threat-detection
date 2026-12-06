# Exploratory lab results

These measurements distinguish weakly labelled capture periods. The same capture sessions appear in training, validation and testing; they do not measure generalization to new recordings or production attacks.

Five-second complete windows; exact packet-byte deduplication within 100 microseconds; RDP/SSH excluded; seed 42; per-session chronological 60/20/20 split with one purged window after each boundary. All modalities and tasks use the same window boundaries and partitions.

| Experiment | Selected model | Validation macro F1 | Test macro F1 | Test balanced accuracy | Binary false-positive rate |
| --- | --- | ---: | ---: | ---: | ---: |
| [packet_binary](packet_binary/metrics.json) | random_forest_depthNone_leaf4 | 0.7914 | 0.7360 | 0.7980 | 0.1818 |
| [packet_multiclass](packet_multiclass/metrics.json) | random_forest_depth8_leaf2 | 0.2552 | 0.2914 | 0.3292 | N/A |
| [fusion_binary](fusion_binary/metrics.json) | random_forest_depthNone_leaf4 | 0.7914 | 0.7793 | 0.8392 | 0.1364 |
| [fusion_multiclass](fusion_multiclass/metrics.json) | logistic_c2 | 0.2824 | 0.1962 | 0.2348 | N/A |

Each selected configuration is refitted on train plus validation before its single test evaluation. Candidate selection uses validation macro F1 only. The table reports every predeclared modality/task; the test set is not used to choose a modality or tune features.

Validation leaderboards include a majority-class dummy. Test confusion matrices, class supports, exact feature names and package versions are in the linked metrics. Models and per-window predictions remain under ignored `artifacts/` locally.

The benign capture alone has truncated packets, background activity may dominate, and there is only one run per scenario. Probability outputs are uncalibrated. A low lab false-positive rate has little evidential value with one benign recording. See [methodology](../docs/methodology.md) for the next independent-session study.

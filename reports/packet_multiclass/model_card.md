# AD telemetry lab model card

**Task:** multiclass. **Selected model:** `random_forest_depth8_leaf2`.

Exploratory within-capture temporal evaluation. Capture windows have weak scenario labels, including background traffic. The same recording session appears in training, validation and test; these results do not establish generalization to independent sessions, hosts, users or environments. Collect multiple independent benign and attack runs before making detection claims.

## Training and evaluation

Each session is sorted by window index and divided chronologically at 60% and 80%. The first 1 window(s) after each boundary are purged. Candidates fit training rows only; preprocessing is inside each fitted pipeline. Selection uses validation macro F1, with deterministic candidate-order ties. The selected configuration is refitted on training plus validation rows and then evaluated once on the held-out test rows. The saved artifact is this evaluated model; test and purged rows are excluded from every fit.

There are 32 numeric `f_` features. Identity, absolute timestamps, labels, capture names and split metadata are excluded from the estimator. Missing values are median-imputed using fitting rows only; all-empty features are retained as zeros. Logistic regression additionally standardizes features. Tree and logistic candidates use balanced class weights; the most-frequent dummy remains an explicit baseline.

Validation macro F1: 0.2552. Test macro F1: 0.2914. Test balanced accuracy: 0.3292.

## Intended use and limitations

Use for reproducible educational comparisons of capture-level scenarios, not autonomous production blocking or claims of attack-packet attribution. Encrypted traffic, background administration, capture duration and collection artifacts can dominate the measurements. Probability outputs are uncalibrated model scores. Binary decisions use the estimator's default class decision, equivalent to a 0.5 probability boundary except ties. One benign run cannot measure robust false-alarm behavior. For deployment evidence, collect multiple days of varied benign activity and repeated attack sessions with verified action boundaries, then hold out complete collection sessions and environments.

Feature importance interpretation: impurity importance; may favor high-cardinality or correlated features.

## Reproduction and artifact handling

Random seed: 42. Versions and class supports are in `metrics.json`; all split assignments, including purge rows, are in `split_assignments.csv`. Local model files contain Python pickle data through joblib: load only trusted artifacts produced by this project.

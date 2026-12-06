"""Small, reproducible baselines for weakly labelled AD lab telemetry.

Only columns beginning with ``f_`` enter an estimator. Session identifiers,
timestamps and labels remain available for audit and split construction only.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


EVALUATION_LIMITATION = (
    "Exploratory within-capture temporal evaluation. Capture windows have weak "
    "scenario labels, including background traffic. The same recording session "
    "appears in training, validation and test; these results do not establish "
    "generalization to independent sessions, hosts, users or environments. "
    "Collect multiple independent benign and attack runs before making detection claims."
)
METADATA_COLUMNS = (
    "experiment_id", "session_id", "window_index", "window_start", "window_end",
    "label", "attack_type", "label_quality",
)


def chronological_split(
    features: pd.DataFrame, gap_windows: int = 1
) -> dict[str, np.ndarray]:
    """Return positional indices for purged 60/20/20 splits in every session.

    One or more complete rows are omitted at the start of each later partition.
    Ten windows are the minimum for a session; additional purge rows may require
    longer sessions. Empty partitions and overlapping windows fail explicitly.
    """
    if isinstance(gap_windows, bool) or not isinstance(gap_windows, int) or gap_windows < 1:
        raise ValueError("gap_windows must be an integer of at least 1.")
    required = {"session_id", "window_index"}
    if not required.issubset(features.columns):
        raise ValueError(f"Missing split metadata: {sorted(required - set(features.columns))}")
    if features.empty:
        raise ValueError("Cannot split an empty feature table.")
    if features["session_id"].isna().any() or features["session_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Every window needs a non-empty session_id.")
    frame = features.reset_index(drop=True)
    ordinal = pd.to_numeric(frame["window_index"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(ordinal).all() or (ordinal < 0).any() or not np.equal(ordinal, np.floor(ordinal)).all():
        raise ValueError("window_index must contain finite non-negative integers.")
    frame = frame.assign(_ordinal=ordinal)
    if frame.duplicated(["session_id", "_ordinal"]).any():
        raise ValueError("Duplicate session_id/window_index pairs are not allowed.")
    result: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    for session, group in frame.groupby("session_id", sort=True):
        group = group.sort_values("_ordinal", kind="stable")
        n = len(group)
        if n < 10:
            raise ValueError(f"Session {session!r} has {n} windows; at least 10 are required.")
        if {"window_start", "window_end"}.issubset(group.columns):
            starts = pd.to_numeric(group["window_start"], errors="raise").to_numpy(dtype=float)
            ends = pd.to_numeric(group["window_end"], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(starts).all() or not np.isfinite(ends).all() or (ends <= starts).any():
                raise ValueError(f"Session {session!r} has invalid window boundaries.")
            if (starts[1:] < ends[:-1]).any():
                raise ValueError(f"Session {session!r} has overlapping or unordered windows.")
        positions = group.index.to_numpy()
        train_end, validation_end = int(n * 0.6), int(n * 0.8)
        partitions = {
            "train": positions[:train_end],
            "validation": positions[train_end + gap_windows:validation_end],
            "test": positions[validation_end + gap_windows:],
        }
        for name, indices in partitions.items():
            if len(indices) == 0:
                raise ValueError(
                    f"Session {session!r} has no {name} windows after purging; "
                    "collect a longer recording or use smaller non-overlapping windows."
                )
            result[name].extend(int(i) for i in indices)
    return {name: np.asarray(indices, dtype=np.int64) for name, indices in result.items()}


def _feature_frame(features: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    if not features.columns.is_unique:
        raise ValueError("Feature table contains duplicate column names.")
    if columns is None:
        columns = [column for column in features.columns if column.startswith("f_")]
    if not columns:
        raise ValueError("No model features found: numeric feature names must begin with f_.")
    missing = sorted(set(columns) - set(features.columns))
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    if any(not column.startswith("f_") for column in columns):
        raise ValueError("Model bundle contains a feature outside the f_ namespace.")
    try:
        numeric = features.loc[:, columns].apply(pd.to_numeric, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Every f_ feature must be numeric; missing values may be NaN.") from exc
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError("Infinite feature values are not allowed.")
    return numeric


def _target(features: pd.DataFrame, task: str) -> pd.Series:
    if task == "binary":
        if "label" not in features:
            raise ValueError("Binary training requires the label column.")
        numeric = pd.to_numeric(features["label"], errors="raise")
        if numeric.isna().any() or set(numeric.unique()) != {0, 1}:
            raise ValueError("Binary labels must include both 0 (benign) and 1 (attack scenario).")
        return numeric.astype(int).reset_index(drop=True)
    if task == "multiclass":
        if "attack_type" not in features:
            raise ValueError("Multiclass training requires the attack_type column.")
        target = features["attack_type"].astype("string").reset_index(drop=True)
        if target.isna().any() or target.str.strip().eq("").any() or target.nunique() < 2:
            raise ValueError("Multiclass targets need at least two non-empty attack_type classes.")
        return target.astype(str)
    raise ValueError("task must be binary or multiclass.")


def _candidate_models(seed: int) -> list[tuple[str, Pipeline]]:
    def pipeline(estimator: Any, scale: bool = False) -> Pipeline:
        steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("classifier", estimator))
        return Pipeline(steps)

    candidates = [("dummy_most_frequent", pipeline(DummyClassifier(strategy="most_frequent")))]
    for c in (0.5, 2.0):
        candidates.append((
            f"logistic_c{c:g}",
            pipeline(LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=seed), True),
        ))
    for name, estimator in (("random_forest", RandomForestClassifier), ("extra_trees", ExtraTreesClassifier)):
        for depth, leaf in ((8, 2), (None, 4)):
            candidates.append((
                f"{name}_depth{depth}_leaf{leaf}",
                pipeline(estimator(
                    n_estimators=160, max_depth=depth, min_samples_leaf=leaf,
                    class_weight="balanced", n_jobs=2, random_state=seed,
                )),
            ))
    return candidates


def _metrics(target: pd.Series, predictions: np.ndarray, probabilities: np.ndarray,
             classes: np.ndarray, task: str) -> dict[str, Any]:
    labels = classes.tolist()
    names = [str(label) for label in labels]
    report = {
        "accuracy": float(accuracy_score(target, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
        "macro_f1": float(f1_score(target, predictions, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(target, predictions, labels=labels, average="weighted", zero_division=0)),
        "matthews_correlation": float(matthews_corrcoef(target, predictions)),
        "confusion_matrix": confusion_matrix(target, predictions, labels=labels).tolist(),
        "confusion_matrix_labels": labels,
        "classification_report": classification_report(
            target, predictions, labels=labels, target_names=names, output_dict=True, zero_division=0,
        ),
        "support": {str(label): int((target == label).sum()) for label in labels},
    }
    if task == "binary":
        positive_index = labels.index(1)
        tn, fp, fn, tp = confusion_matrix(target, predictions, labels=[0, 1]).ravel()
        report.update({
            "false_positive_rate": float(fp / (tn + fp)),
            "attack_recall": float(tp / (tp + fn)),
            "roc_auc": float(roc_auc_score(target, probabilities[:, positive_index])),
            "average_precision": float(average_precision_score(target, probabilities[:, positive_index])),
            "decision_threshold": 0.5,
        })
    return report


def train_models(
    features: pd.DataFrame,
    output_dir: Path,
    task: str = "binary",
    seed: int = 42,
    gap_windows: int = 1,
) -> dict[str, Any]:
    """Select on validation macro F1, refit on train+validation, then test once.

    Purged rows and test rows never enter fitting. Candidate estimators and their
    preprocessing are fitted on training only during selection. The saved model
    is the exact refitted estimator evaluated on test; test is never refitted.
    """
    frame = features.reset_index(drop=True)
    x = _feature_frame(frame)
    y = _target(frame, task)
    split = chronological_split(frame, gap_windows)
    classes = sorted(y.unique().tolist())
    for partition, indices in split.items():
        missing = set(classes) - set(y.iloc[indices].unique())
        if missing:
            raise ValueError(
                f"{partition} partition is missing target classes {sorted(missing)}. "
                "Collect longer or repeated labelled sessions; do not replace this with a random packet split."
            )
    leaderboard: list[dict[str, Any]] = []
    candidate_models = _candidate_models(seed)
    winner_name, winner_estimator, best_score = "", None, -1.0
    for name, candidate in candidate_models:
        candidate.fit(x.iloc[split["train"]], y.iloc[split["train"]])
        predicted = candidate.predict(x.iloc[split["validation"]])
        score = float(f1_score(y.iloc[split["validation"]], predicted, labels=classes, average="macro", zero_division=0))
        leaderboard.append({
            "candidate": name,
            "validation_macro_f1": score,
            "validation_balanced_accuracy": float(balanced_accuracy_score(y.iloc[split["validation"]], predicted)),
            "validation_accuracy": float(accuracy_score(y.iloc[split["validation"]], predicted)),
        })
        if score > best_score:
            winner_name, winner_estimator, best_score = name, candidate, score
    assert winner_estimator is not None
    # Hyperparameters and candidate choice are now frozen. Test has not been read.
    fit_indices = np.concatenate([split["train"], split["validation"]])
    final_model = clone(winner_estimator).fit(x.iloc[fit_indices], y.iloc[fit_indices])
    predictions = final_model.predict(x.iloc[split["test"]])
    probabilities = final_model.predict_proba(x.iloc[split["test"]])
    test_metrics = _metrics(y.iloc[split["test"]], predictions, probabilities, final_model.classes_, task)
    split_summary = {
        partition: {
            "rows": int(len(indices)),
            "class_support": {str(label): int((y.iloc[indices] == label).sum()) for label in classes},
        }
        for partition, indices in split.items()
    }
    split_summary["purged"] = {"rows": int(len(frame) - sum(len(indices) for indices in split.values()))}
    versions = {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
    }
    report: dict[str, Any] = {
        "task": task,
        "selected_model": winner_name,
        "selection_metric": "validation_macro_f1",
        "selection_score": best_score,
        "selection_tie_break": "first candidate in the fixed candidate list",
        "seed": seed,
        "feature_columns": list(x.columns),
        "feature_count": len(x.columns),
        "evaluation": "purged chronological 60/20/20 within each session",
        "gap_windows": gap_windows,
        "limitation": EVALUATION_LIMITATION,
        "final_model_fit": "train plus validation; purge and test rows excluded",
        "final_model_fit_rows": int(len(fit_indices)),
        "splits": split_summary,
        "test": test_metrics,
        "versions": versions,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Serialize JSON before saving any model so invalid numbers cannot hide in a report.
    json_text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (output_dir / "metrics.json").write_text(json_text, encoding="utf-8")
    pd.DataFrame(leaderboard).sort_values("validation_macro_f1", ascending=False, kind="stable").to_csv(
        output_dir / "validation_leaderboard.csv", index=False,
    )
    bundle = {
        "format_version": 1, "model": final_model, "feature_columns": list(x.columns),
        "task": task, "classes": final_model.classes_.tolist(), "report": report,
    }
    joblib.dump(bundle, output_dir / "model.joblib", compress=3)
    test_predictions = frame.iloc[split["test"]][[c for c in METADATA_COLUMNS if c in frame]].copy()
    test_predictions["prediction"] = predictions
    for i, label in enumerate(final_model.classes_):
        test_predictions[f"probability_{label}"] = probabilities[:, i]
    test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    assignment = frame[[c for c in METADATA_COLUMNS if c in frame]].copy()
    assignment["partition"] = "purged"
    for name, positions in split.items():
        assignment.loc[positions, "partition"] = name
    assignment.to_csv(output_dir / "split_assignments.csv", index=False)
    estimator = final_model.named_steps["classifier"]
    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
        importance_kind = "impurity importance; may favor high-cardinality or correlated features"
    elif hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_).mean(axis=0)
        importance_kind = "mean absolute coefficient after standardization"
    else:
        importance = np.zeros(len(x.columns))
        importance_kind = "not available for dummy baseline"
    pd.DataFrame({"feature": x.columns, "importance": importance}).sort_values(
        "importance", ascending=False, kind="stable",
    ).to_csv(output_dir / "feature_importance.csv", index=False)
    (output_dir / "model_card.md").write_text(
        "# AD telemetry lab model card\n\n"
        f"**Task:** {task}. **Selected model:** `{winner_name}`.\n\n"
        f"{EVALUATION_LIMITATION}\n\n"
        "## Training and evaluation\n\n"
        "Each session is sorted by window index and divided chronologically at 60% and 80%. "
        f"The first {gap_windows} window(s) after each boundary are purged. "
        "Candidates fit training rows only; preprocessing is inside each fitted pipeline. "
        "Selection uses validation macro F1, with deterministic candidate-order ties. "
        "The selected configuration is refitted on training plus validation rows and then evaluated once "
        "on the held-out test rows. The saved artifact is this evaluated model; test and purged rows "
        "are excluded from every fit.\n\n"
        f"There are {len(x.columns)} numeric `f_` features. Identity, absolute timestamps, labels, "
        "capture names and split metadata are excluded from the estimator. Missing values are "
        "median-imputed using fitting rows only; all-empty features are retained as zeros. "
        "Logistic regression additionally standardizes features. Tree and logistic candidates use "
        "balanced class weights; the most-frequent dummy remains an explicit baseline.\n\n"
        f"Validation macro F1: {best_score:.4f}. Test macro F1: {test_metrics['macro_f1']:.4f}. "
        f"Test balanced accuracy: {test_metrics['balanced_accuracy']:.4f}.\n\n"
        "## Intended use and limitations\n\n"
        "Use for reproducible educational comparisons of capture-level scenarios, not autonomous "
        "production blocking or claims of attack-packet attribution. Encrypted traffic, background "
        "administration, capture duration and collection artifacts can dominate the measurements. "
        "Probability outputs are uncalibrated model scores. Binary decisions use the estimator's "
        "default class decision, equivalent to a 0.5 probability boundary except ties. "
        "One benign run cannot measure robust false-alarm behavior. For deployment evidence, collect "
        "multiple days of varied benign activity and repeated attack sessions with verified action "
        "boundaries, then hold out complete collection sessions and environments.\n\n"
        f"Feature importance interpretation: {importance_kind}.\n\n"
        "## Reproduction and artifact handling\n\n"
        f"Random seed: {seed}. Versions and class supports are in `metrics.json`; all split "
        "assignments, including purge rows, are in `split_assignments.csv`. Local model files "
        "contain Python pickle data through joblib: load only trusted artifacts produced by this project.\n",
        encoding="utf-8",
    )
    return report


def predict_features(features: pd.DataFrame, model_path: Path) -> pd.DataFrame:
    """Predict prepared windows using a trusted local model bundle.

    Feature order is restored from the bundle. Extra metadata does not influence
    predictions; missing required features fail instead of being silently zeroed.
    Loading joblib artifacts can execute code, so callers must trust model_path.
    """
    bundle = joblib.load(Path(model_path))
    if not isinstance(bundle, dict) or bundle.get("format_version") != 1:
        raise ValueError("Unsupported model bundle format.")
    x = _feature_frame(features, bundle["feature_columns"])
    model = bundle["model"]
    output = features[[c for c in METADATA_COLUMNS if c in features]].copy()
    if features.empty:
        output["prediction"] = pd.Series(dtype=str)
        for label in bundle["classes"]:
            output[f"probability_{label}"] = pd.Series(dtype=float)
        return output
    output["prediction"] = model.predict(x)
    probabilities = model.predict_proba(x)
    for i, label in enumerate(model.classes_):
        output[f"probability_{label}"] = probabilities[:, i]
    return output

"""Behavioral checks for temporal isolation and the estimator input boundary."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from adlab_ml.modeling import chronological_split, predict_features, train_models


def example_features(n=20):
    rows = []
    for session, label, attack_type in (("normal_run", 0, "BENIGN"), ("attack_run", 1, "SCAN")):
        for i in range(n):
            rows.append({
                "experiment_id": session, "session_id": session,
                "window_index": i, "window_start": i * 5.0, "window_end": (i + 1) * 5.0,
                "label": label, "attack_type": attack_type, "label_quality": "scenario",
                "f_rate": float(label * 100 + i % 3), "f_missing": np.nan,
                # Deliberate perfect non-feature leakage must never enter training.
                "leaked_target": label,
            })
    return pd.DataFrame(rows)


class TemporalSplitTests(unittest.TestCase):
    def test_disjoint_temporal_partitions_have_purge_gaps(self):
        frame = example_features()
        partitions = chronological_split(frame)
        for first in partitions:
            for second in partitions:
                if first != second:
                    self.assertFalse(set(partitions[first]) & set(partitions[second]))
        for session in frame["session_id"].unique():
            indices = {}
            for name, positions in partitions.items():
                partition = frame.iloc[positions]
                indices[name] = partition.loc[
                    partition["session_id"].eq(session), "window_index"
                ]
            self.assertGreater(indices["validation"].min() - indices["train"].max(), 1)
            self.assertGreater(indices["test"].min() - indices["validation"].max(), 1)
        shuffled = frame.sample(frac=1, random_state=5).reset_index(drop=True)
        shuffled_splits = chronological_split(shuffled)
        for name, positions in partitions.items():
            expected = set(map(tuple, frame.iloc[positions][["session_id", "window_index"]].to_numpy()))
            actual = set(map(tuple, shuffled.iloc[shuffled_splits[name]][["session_id", "window_index"]].to_numpy()))
            self.assertEqual(expected, actual)

    def test_rejects_too_short_duplicate_and_overlapping_windows(self):
        with self.assertRaisesRegex(ValueError, "at least 10"):
            chronological_split(example_features(9))
        duplicate = example_features()
        duplicate.loc[1, "window_index"] = 0
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            chronological_split(duplicate)
        overlap = example_features()
        overlap.loc[1, "window_start"] = 4
        with self.assertRaisesRegex(ValueError, "overlapping"):
            chronological_split(overlap)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            chronological_split(example_features(), gap_windows=0)


class ModelBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.output = Path(cls.temp.name)
        cls.frame = example_features()
        cls.report = train_models(cls.frame, cls.output)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_only_numeric_feature_namespace_enters_estimator(self):
        self.assertEqual(self.report["feature_columns"], ["f_rate", "f_missing"])
        before = predict_features(self.frame, self.output / "model.joblib")
        changed = self.frame.copy()
        for column in ("experiment_id", "session_id", "window_start", "window_end", "label", "attack_type", "leaked_target"):
            changed[column] = "unrelated_metadata"
        after = predict_features(changed, self.output / "model.joblib")
        np.testing.assert_array_equal(before["prediction"], after["prediction"])
        np.testing.assert_allclose(before[["probability_0", "probability_1"]], after[["probability_0", "probability_1"]])
        with self.assertRaisesRegex(ValueError, "Missing model features"):
            predict_features(self.frame.drop(columns="f_rate"), self.output / "model.joblib")

    def test_reports_fit_scope_and_preserves_test_rows(self):
        report = json.loads((self.output / "metrics.json").read_text())
        assignments = pd.read_csv(self.output / "split_assignments.csv")
        self.assertEqual(len(assignments), len(self.frame))
        self.assertEqual(report["final_model_fit_rows"], (assignments["partition"].isin(["train", "validation"])).sum())
        self.assertEqual(len(pd.read_csv(self.output / "test_predictions.csv")), report["splits"]["test"]["rows"])
        self.assertIn("within-capture", report["limitation"])
        self.assertIn("false_positive_rate", report["test"])
        self.assertFalse(any("test" in c for c in pd.read_csv(self.output / "validation_leaderboard.csv").columns))

    def test_fails_when_a_class_exists_only_in_test(self):
        frame = example_features()
        frame["label"] = 0
        frame.loc[(frame["session_id"] == "attack_run") & (frame["window_index"] >= 17), "label"] = 1
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "train partition is missing"):
                train_models(frame, Path(folder))

    def test_rejects_invalid_numeric_features(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = example_features()
            bad.loc[0, "f_rate"] = np.inf
            with self.assertRaisesRegex(ValueError, "Infinite"):
                train_models(bad, Path(folder))

    def test_multiclass_uses_scenario_names_and_preserves_probability_order(self):
        third_class = example_features().query("session_id == 'attack_run'").copy()
        third_class["session_id"] = "second_attack_run"
        third_class["attack_type"] = "AUTH_ABUSE"
        third_class["f_rate"] += 100.0
        frame = pd.concat([example_features(), third_class], ignore_index=True)
        with tempfile.TemporaryDirectory() as folder:
            report = train_models(frame, Path(folder), task="multiclass")
            self.assertEqual(set(report["test"]["support"]), {"BENIGN", "SCAN", "AUTH_ABUSE"})
            prediction = predict_features(frame, Path(folder) / "model.joblib")
            probability_columns = [c for c in prediction if c.startswith("probability_")]
            self.assertEqual(probability_columns, ["probability_AUTH_ABUSE", "probability_BENIGN", "probability_SCAN"])
            np.testing.assert_allclose(prediction[probability_columns].sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()

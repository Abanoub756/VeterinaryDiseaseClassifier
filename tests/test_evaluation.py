"""Tests for the metric calculations, including the awkward edge cases."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src import evaluation  # noqa: E402


class _StubModel:
    """Minimal stand-in that returns fixed predictions and probabilities."""

    def __init__(self, predictions, probabilities=None, classes=None):
        self._predictions = np.asarray(predictions)
        self._probabilities = None if probabilities is None else np.asarray(probabilities)
        self.classes_ = (
            np.asarray(classes)
            if classes is not None
            else np.asarray(sorted(set(self._predictions.tolist())))
        )

    def predict(self, features):  # noqa: D401 - test helper
        return self._predictions[: len(features)]

    def predict_proba(self, features):
        if self._probabilities is None:
            raise AttributeError("this stub has no probabilities")
        return self._probabilities[: len(features)]


class _StubWithoutProbabilities:
    """Stub model without ``predict_proba``, like a plain LinearSVC."""

    def __init__(self, predictions):
        self._predictions = np.asarray(predictions)
        self.classes_ = np.asarray(sorted(set(self._predictions.tolist())))

    def predict(self, features):
        return self._predictions[: len(features)]


def _features(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame({"feature": np.arange(n_rows, dtype=float)})


def test_metrics_match_manual_calculation() -> None:
    y_true = pd.Series(["A", "A", "B", "B", "C", "C"])
    y_pred = ["A", "B", "B", "B", "C", "A"]
    model = _StubWithoutProbabilities(y_pred)

    result = evaluation.evaluate_classifier(model, _features(6), y_true, model_name="stub")

    assert result["accuracy"] == pytest.approx(3 / 6)
    # Class A: 1 correct of 2 predicted, recall 1 of 2
    # Per-class recall: A 1/2, B 2/2, C 1/2
    assert result["recall_macro"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    assert result["n_test_samples"] == 6
    assert result["labels"] == ["A", "B", "C"]
    assert np.asarray(result["confusion_matrix"]).shape == (3, 3)
    assert np.asarray(result["confusion_matrix"]).sum() == 6


def test_confusion_matrix_layout() -> None:
    y_true = pd.Series(["A", "A", "B", "B"])
    y_pred = ["A", "B", "B", "B"]
    model = _StubWithoutProbabilities(y_pred)
    result = evaluation.evaluate_classifier(model, _features(4), y_true)
    matrix = evaluation.confusion_matrix_frame(result["confusion_matrix"], result["labels"])
    assert matrix.loc["A", "A"] == 1
    assert matrix.loc["A", "B"] == 1
    assert matrix.loc["B", "B"] == 2


def test_single_class_predictions_do_not_crash() -> None:
    y_true = pd.Series(["A", "A", "B", "B"])
    y_pred = ["A", "A", "A", "A"]
    model = _StubWithoutProbabilities(y_pred)
    result = evaluation.evaluate_classifier(model, _features(4), y_true)
    assert result["accuracy"] == pytest.approx(0.5)
    # Class A scores 1.0, class B scores 0.0, so the macro average is 0.5
    assert result["f1_macro"] == pytest.approx(0.5)
    assert result["roc_auc_ovr_macro"] is None
    assert result["roc_auc_reason"]


def test_roc_auc_present_with_probabilities() -> None:
    y_true = pd.Series(["A", "A", "B", "B"])
    probabilities = np.array(
        [[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8]]
    )
    model = _StubModel(["A", "A", "B", "B"], probabilities, classes=["A", "B"])
    result = evaluation.evaluate_classifier(model, _features(4), y_true)
    assert result["roc_auc_ovr_macro"] is not None
    assert 0.5 <= result["roc_auc_ovr_macro"] <= 1.0


def test_roc_auc_missing_without_probabilities() -> None:
    model = _StubWithoutProbabilities(["A", "B", "A", "B"])
    result = evaluation.evaluate_classifier(model, _features(4), pd.Series(["A", "B", "A", "B"]))
    assert result["roc_auc_ovr_macro"] is None
    assert "probability" in (result["roc_auc_reason"] or "").lower()


def test_roc_curve_data_per_class() -> None:
    y_true = pd.Series(["A", "A", "B", "B", "C", "C"])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.1, 0.8],
            [0.1, 0.2, 0.7],
        ]
    )
    model = _StubModel(
        ["A", "A", "B", "B", "C", "C"], probabilities, classes=["A", "B", "C"]
    )
    curves = evaluation.roc_curve_data(model, _features(6), y_true)
    assert curves is not None
    assert set(curves) == {"A", "B", "C"}
    for data in curves.values():
        assert len(data["fpr"]) == len(data["tpr"])
        assert 0.0 <= data["auc"] <= 1.0


def test_build_metrics_table() -> None:
    results = {
        "Model A": {
            "model": "Model A",
            "accuracy": 0.8,
            "precision_macro": 0.7,
            "recall_macro": 0.6,
            "f1_macro": 0.65,
            "f1_weighted": 0.79,
            "balanced_accuracy": 0.6,
            "roc_auc_ovr_macro": None,
            "training_time_seconds": 1.5,
            "inference_time_ms_per_sample": 0.02,
            "n_test_samples": 40,
        },
        "Model B": {
            "model": "Model B",
            "accuracy": 0.9,
            "precision_macro": 0.85,
            "recall_macro": 0.8,
            "f1_macro": 0.82,
            "f1_weighted": 0.9,
            "balanced_accuracy": 0.8,
            "roc_auc_ovr_macro": 0.93,
            "training_time_seconds": 3.0,
            "inference_time_ms_per_sample": 0.05,
            "n_test_samples": 40,
        },
    }
    table = evaluation.build_metrics_table(results)
    assert list(table["model"]) == ["Model A", "Model B"]
    assert "f1_macro" in table.columns
    assert pd.isna(table.loc[table["model"] == "Model A", "roc_auc_ovr_macro"]).iloc[0]


def test_per_class_metrics_table() -> None:
    y_true = pd.Series(["A", "A", "B", "B"])
    model = _StubWithoutProbabilities(["A", "B", "B", "B"])
    table = evaluation.per_class_metrics(model, _features(4), y_true, "stub")
    assert set(table["disease_class"]) >= {"A", "B"}
    assert set(table["model"]) == {"stub"}
    assert {"precision", "recall", "f1_score", "support"} <= set(table.columns)


def test_select_best_model_prefers_highest_macro_f1() -> None:
    table = pd.DataFrame(
        {
            "model": ["A", "B"],
            "f1_macro": [0.4, 0.7],
            "balanced_accuracy": [0.5, 0.6],
        }
    )
    best, reason = evaluation.select_best_model(table)
    assert best == "B"
    assert "B" in reason


def test_select_best_model_without_results() -> None:
    best, reason = evaluation.select_best_model(pd.DataFrame())
    assert best is None
    assert reason


def test_metric_definitions_cover_metric_columns() -> None:
    for column in evaluation.METRIC_COLUMNS:
        if column in {"model", "cv_f1_macro"}:
            continue
        assert column in evaluation.METRIC_DEFINITIONS, column
    assert config.TARGET_COLUMN

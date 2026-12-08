"""Evaluation metrics for the trained classifiers.

Every function returns values computed from real predictions.  When a metric
cannot be defined (for example ROC-AUC for a model without probabilities, or
for a class that never appears in the test split) the result is ``None`` plus a
reason, never a made-up number.
"""

from __future__ import annotations

import time
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

__all__ = [
    "METRIC_DEFINITIONS",
    "METRIC_COLUMNS",
    "evaluate_classifier",
    "measure_inference_time",
    "confusion_matrix_frame",
    "classification_report_frame",
    "per_class_metrics",
    "build_metrics_table",
    "roc_curve_data",
    "select_best_model",
]

#: Column names used in the metrics table, in display order.
METRIC_COLUMNS: list[str] = [
    "model",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "balanced_accuracy",
    "roc_auc_ovr_macro",
    "cv_f1_macro",
    "training_time_seconds",
    "inference_time_ms_per_sample",
    "n_test_samples",
]

#: Plain-English explanations used by the README and the Streamlit app.
METRIC_DEFINITIONS: dict[str, str] = {
    "accuracy": (
        "Share of all test records that were labelled correctly. Easy to read, but "
        "misleading when one disease is much more common than the others: predicting "
        "the common disease every time can still give a high accuracy."
    ),
    "precision_macro": (
        "For each disease, of the records the model called that disease, how many "
        "really had it. The macro average takes the unweighted mean over classes, so "
        "a rare disease counts as much as a common one."
    ),
    "recall_macro": (
        "For each disease, of the records that really had it, how many the model "
        "found. This is the metric to watch in a medical setting: a missed disease "
        "(false negative) is usually worse than a false alarm."
    ),
    "f1_macro": (
        "Harmonic mean of precision and recall, averaged over classes without "
        "weighting. It drops sharply when the model ignores a rare class, which is "
        "why it is the main selection metric here."
    ),
    "f1_weighted": (
        "F1 averaged with each class weighted by its number of records. It stays "
        "close to accuracy and hides rare-class failures, so it is reported next to "
        "the macro scores rather than instead of them."
    ),
    "balanced_accuracy": (
        "Average of the per-class recalls. It equals accuracy when the classes are "
        "balanced and falls below it when the model favours frequent classes."
    ),
    "roc_auc_ovr_macro": (
        "One-vs-rest ROC-AUC averaged over classes: the chance that a random record "
        "of a given disease scores higher for that disease than a random record of "
        "another class. Only available for models that output probabilities and when "
        "the test split contains at least two classes."
    ),
    "training_time_seconds": (
        "Wall-clock seconds needed to tune (cross-validated search) and refit the "
        "model on the training split."
    ),
    "inference_time_ms_per_sample": (
        "Milliseconds needed for one prediction, measured on the test split."
    ),
    "n_test_samples": "Number of held-out records used for every metric in that row.",
}


def measure_inference_time(model: object, features: pd.DataFrame, repeats: int = 1) -> float:
    """Return seconds per sample spent in ``model.predict``."""
    if len(features) == 0:
        return float("nan")
    best = float("inf")
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        model.predict(features)
        elapsed = time.perf_counter() - started
        best = min(best, elapsed)
    return best / len(features)


def _positive_probabilities(model: object, features: pd.DataFrame) -> np.ndarray | None:
    """Return a ``(n_samples, n_classes)`` probability matrix, or ``None``."""
    if not hasattr(model, "predict_proba"):
        return None
    try:
        probabilities = model.predict_proba(features)
    except Exception:
        return None
    array = np.asarray(probabilities, dtype=float)
    if array.ndim != 2 or array.size == 0:
        return None
    if not np.all(np.isfinite(array)):
        return None
    return array


def evaluate_classifier(
    model: object,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    training_time_seconds: float | None = None,
    model_name: str = "model",
) -> dict:
    """Compute every requested metric for one fitted model on the test split.

    The result is a plain dictionary so it can be stored as JSON.
    """
    y_true = np.asarray(y_test)
    y_pred = np.asarray(model.predict(x_test))

    labels = sorted({str(label) for label in y_true} | {str(label) for label in y_pred})
    notes: list[str] = []

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    try:
        balanced = float(balanced_accuracy_score(y_true, y_pred))
    except Exception as exc:  # pragma: no cover - defensive
        balanced = float("nan")
        notes.append(f"Balanced accuracy could not be computed: {exc}")

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )

    roc_auc: float | None = None
    roc_auc_reason: str | None = None
    probabilities = _positive_probabilities(model, x_test)
    if probabilities is None:
        roc_auc_reason = "This model does not provide usable probability scores."
    else:
        classes = [str(c) for c in getattr(model, "classes_", [])]
        try:
            if len(classes) < 2:
                roc_auc_reason = "ROC-AUC needs at least two classes."
            elif probabilities.shape[1] != len(classes):
                roc_auc_reason = "Probability columns do not match the model's classes."
            elif len(set(np.unique(y_true))) < 2:
                roc_auc_reason = "The test split contains a single class."
            else:
                roc_auc = float(
                    roc_auc_score(
                        y_true,
                        probabilities,
                        multi_class="ovr",
                        average="macro",
                        labels=classes,
                    )
                )
        except ValueError as exc:
            roc_auc_reason = f"ROC-AUC is undefined for this split: {exc}"

    inference_seconds = measure_inference_time(model, x_test)

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "balanced_accuracy": balanced,
        "roc_auc_ovr_macro": roc_auc,
        "roc_auc_reason": roc_auc_reason,
        "training_time_seconds": (
            float(training_time_seconds) if training_time_seconds is not None else None
        ),
        "inference_time_ms_per_sample": inference_seconds * 1000.0,
        "n_test_samples": int(len(y_true)),
        "n_classes_in_test": int(len(labels)),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "notes": notes,
    }


def confusion_matrix_frame(matrix: Sequence[Sequence[int]], labels: Sequence[str]) -> pd.DataFrame:
    """Turn a confusion matrix into a labelled DataFrame."""
    return pd.DataFrame(matrix, index=list(labels), columns=list(labels))


def classification_report_frame(report: dict, labels: Iterable[str] | None = None) -> pd.DataFrame:
    """Turn ``classification_report(output_dict=True)`` into a tidy table."""
    if not report:
        return pd.DataFrame()
    rows = []
    for label, values in report.items():
        if not isinstance(values, dict):
            continue
        if labels is not None and label not in set(labels):
            continue
        rows.append(
            {
                "class": label,
                "precision": values.get("precision"),
                "recall": values.get("recall"),
                "f1_score": values.get("f1-score"),
                "support": values.get("support"),
            }
        )
    return pd.DataFrame(rows)


def per_class_metrics(
    model: object,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> pd.DataFrame:
    """Per-class precision, recall, F1 and support for one model."""
    y_true = np.asarray(y_test)
    y_pred = np.asarray(model.predict(x_test))
    labels = sorted({str(label) for label in y_true} | {str(label) for label in y_pred})
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    table = classification_report_frame(report, labels=labels)
    if table.empty:
        return table
    table.insert(0, "model", model_name)
    return table.rename(columns={"class": "disease_class"})


def build_metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    """Build the comparison table, one row per model."""
    rows = []
    for name, result in results.items():
        row = {"model": name}
        for column in METRIC_COLUMNS:
            if column == "model":
                continue
            row[column] = result.get(column)
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    table = pd.DataFrame(rows)
    ordered = [c for c in METRIC_COLUMNS if c in table.columns]
    extra = [c for c in table.columns if c not in ordered]
    return table.loc[:, ordered + extra]


def roc_curve_data(model: object, x_test: pd.DataFrame, y_test: pd.Series) -> dict | None:
    """Per-class ROC curves for one model, or ``None`` when unavailable."""
    probabilities = _positive_probabilities(model, x_test)
    if probabilities is None:
        return None
    classes = [str(c) for c in getattr(model, "classes_", [])]
    if len(classes) < 2 or probabilities.shape[1] != len(classes):
        return None

    y_true = np.asarray(y_test)
    present = [c for c in classes if c in set(str(v) for v in y_true)]
    if len(present) < 2:
        return None

    curves: dict[str, dict] = {}
    for index, label in enumerate(classes):
        binary_truth = np.array([str(value) == label for value in y_true])
        if binary_truth.sum() == 0 or binary_truth.sum() == len(binary_truth):
            continue
        fpr, tpr, _ = roc_curve(binary_truth, probabilities[:, index])
        curves[label] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(auc(fpr, tpr)),
        }
    return curves or None


def select_best_model(metrics: pd.DataFrame, metric: str = "f1_macro") -> tuple[str | None, str]:
    """Pick the best model by ``metric`` (macro F1 by default).

    Ties are broken by balanced accuracy.  The explanation says plainly that
    this is the best model *for this dataset and split*, not a universal claim.
    """
    if metrics.empty or metric not in metrics.columns:
        return None, "No evaluation results are available yet."
    ranked = metrics.dropna(subset=[metric]).sort_values(
        by=[metric, "balanced_accuracy"], ascending=False
    )
    if ranked.empty:
        return None, f"No model produced a value for {metric}."
    best = ranked.iloc[0]
    reason = (
        f"{best['model']} has the highest {metric} on the held-out test set "
        f"({best[metric]:.4f}), with balanced accuracy {best['balanced_accuracy']:.4f}. "
        "This ranks the models on this dataset and this split only; it does not mean "
        "the algorithm is better in general."
    )
    return str(best["model"]), reason

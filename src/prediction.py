"""Prediction interface used by the Streamlit playground.

The functions here only ever use the pipelines produced by the real experiment
pipeline.  There is no separate hardcoded model and no fallback that invents a
prediction: if no trained model is available, the caller is told so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

import config
from src import preprocessing

__all__ = [
    "DISCLAIMER",
    "ModelPrediction",
    "build_training_profile",
    "build_input_frame",
    "check_value_warnings",
    "predict_with_models",
    "summarise_predictions",
]

DISCLAIMER = (
    "These outputs come from statistical models trained on a public dataset. "
    "They are for education and demonstration only and are not a veterinary "
    "diagnosis. A real case needs an examination by a qualified veterinarian, "
    "and the models only know the species and diseases that appear in the "
    "training data."
)


@dataclass
class ModelPrediction:
    """One model's answer for one input row."""

    model_name: str
    predicted_label: str | None
    probabilities: dict[str, float] | None = None
    error: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def confidence(self) -> float | None:
        """Probability of the predicted class, when the model provides one."""
        if not self.probabilities or self.predicted_label is None:
            return None
        return self.probabilities.get(self.predicted_label)


# ---------------------------------------------------------------------------
# Training profile: the ranges and categories the models actually saw
# ---------------------------------------------------------------------------


def build_training_profile(x_train: pd.DataFrame) -> dict:
    """Record the value ranges and categories present in the training data.

    Used to warn the user when a typed value is outside anything the models
    were trained on, and to list the valid options in the interface.
    """
    cleaned = preprocessing.clean_feature_frame(x_train)

    numeric: dict[str, dict] = {}
    for column in config.NUMERIC_FEATURES:
        if column not in cleaned.columns:
            continue
        series = pd.to_numeric(cleaned[column], errors="coerce")
        if series.notna().any():
            numeric[column] = {
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
            }
        else:
            numeric[column] = {"min": None, "max": None, "median": None}

    categorical: dict[str, list[str]] = {}
    for column in config.CATEGORICAL_FEATURES:
        if column not in cleaned.columns:
            continue
        values = cleaned[column].dropna().astype(str).value_counts()
        categorical[column] = [str(value) for value in values.index]

    return {
        "numeric": numeric,
        "categorical": categorical,
        "n_training_rows": int(len(cleaned)),
    }


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def build_input_frame(values: Mapping[str, object]) -> pd.DataFrame:
    """Build a one-row feature frame from a mapping of user inputs.

    Missing keys become ``NaN`` so the fitted imputers handle them exactly as
    they handle missing values in training data.
    """
    row = {column: values.get(column, np.nan) for column in config.FEATURE_COLUMNS}
    frame = pd.DataFrame([row], columns=config.FEATURE_COLUMNS)
    return preprocessing.clean_feature_frame(frame)


def check_value_warnings(input_frame: pd.DataFrame, profile: dict) -> list[str]:
    """Warn about values the models have never seen.

    Two kinds of warning are produced: numbers outside the training range, and
    categories that did not appear in the training data (those are ignored by
    the one-hot encoder, so the prediction relies on the remaining features).
    """
    warnings: list[str] = []
    numeric_profile = profile.get("numeric", {})
    categorical_profile = profile.get("categorical", {})

    for column in config.NUMERIC_FEATURES:
        if column not in input_frame.columns:
            continue
        info = numeric_profile.get(column)
        if not info or info.get("min") is None:
            continue
        value = input_frame[column].iloc[0]
        if pd.isna(value):
            warnings.append(f"{column} is empty; the median of the training data will be used.")
            continue
        if value < info["min"] or value > info["max"]:
            warnings.append(
                f"{column} = {value:g} is outside the range seen in training "
                f"({info['min']:g} to {info['max']:g}). The prediction is an extrapolation."
            )

    for column in config.CATEGORICAL_FEATURES:
        if column not in input_frame.columns:
            continue
        known = set(categorical_profile.get(column, []))
        value = input_frame[column].iloc[0]
        if pd.isna(value):
            continue
        if known and str(value) not in known:
            warnings.append(
                f"{column} = '{value}' was not present in the training data. "
                "The model ignores this value (one-hot encoder with handle_unknown='ignore')."
            )

    return warnings


def predict_with_models(
    models: Mapping[str, object],
    input_frame: pd.DataFrame,
) -> list[ModelPrediction]:
    """Ask every trained pipeline for a prediction.

    A failing model is reported with its error instead of breaking the page.
    """
    predictions: list[ModelPrediction] = []
    for name, model in models.items():
        try:
            predicted = model.predict(input_frame)[0]
            label = str(predicted)
            probabilities = None
            if hasattr(model, "predict_proba"):
                try:
                    raw = np.asarray(model.predict_proba(input_frame), dtype=float)[0]
                    classes = [str(c) for c in getattr(model, "classes_", [])]
                    if len(classes) == len(raw) and np.all(np.isfinite(raw)):
                        probabilities = {
                            str(label_name): float(prob)
                            for label_name, prob in zip(classes, raw)
                        }
                except Exception:
                    probabilities = None
            predictions.append(
                ModelPrediction(
                    model_name=name,
                    predicted_label=label,
                    probabilities=probabilities,
                )
            )
        except Exception as exc:
            predictions.append(
                ModelPrediction(
                    model_name=name,
                    predicted_label=None,
                    probabilities=None,
                    error=f"Prediction failed: {exc}",
                )
            )
    return predictions


def summarise_predictions(predictions: list[ModelPrediction]) -> pd.DataFrame:
    """Turn per-model predictions into a comparison table."""
    rows = []
    for item in predictions:
        rows.append(
            {
                "model": item.model_name,
                "predicted_disease": item.predicted_label if item.error is None else "-",
                "confidence": item.confidence,
                "error": item.error or "",
            }
        )
    return pd.DataFrame(rows, columns=["model", "predicted_disease", "confidence", "error"])

"""Tests for value parsing, preprocessing pipelines and the split helpers."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src import preprocessing  # noqa: E402


def _synthetic_features(n_rows: int = 60, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Small synthetic feature table with three balanced classes."""
    rng = np.random.default_rng(seed)
    animals = ["Dog", "Cat", "Cow"]
    diseases = ["Healthy", "Infection", "Lameness"]
    rows = []
    for index in range(n_rows):
        rows.append(
            {
                "Animal_Type": animals[index % 3],
                "Breed": f"Breed{index % 4}",
                "Age": float(rng.integers(1, 12)),
                "Gender": ["Male", "Female"][index % 2],
                "Weight": float(rng.integers(5, 60)),
                "Symptom_1": ["Coughing", "Vomiting", "None"][index % 3],
                "Symptom_2": ["Fever", "None"][index % 2],
                "Symptom_3": "None",
                "Symptom_4": "None",
                "Duration": ["3 days", "1 week", "2 weeks"][index % 3],
                "Appetite_Loss": ["Yes", "No"][index % 2],
                "Vomiting": "No",
                "Diarrhea": "No",
                "Coughing": ["Yes", "No"][index % 2],
                "Labored_Breathing": "No",
                "Lameness": "No",
                "Skin_Lesions": "No",
                "Nasal_Discharge": "No",
                "Eye_Discharge": "No",
                "Body_Temperature": ["38.5 C", "39.5 C", "40.1 C"][index % 3],
                "Heart_Rate": float(rng.integers(60, 120)),
            }
        )
    features = pd.DataFrame(rows, columns=config.FEATURE_COLUMNS)
    target = pd.Series([diseases[index % 3] for index in range(n_rows)], name=config.TARGET_COLUMN)
    return features, target


# ---------------------------------------------------------------------------
# Duration parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("3 days", 3.0),
        ("1 week", 7.0),
        ("2 weeks", 14.0),
        ("48 hours", 2.0),
        ("1 month", 30.0),
        ("1 year", 365.0),
        ("5", 5.0),
        (7, 7.0),
        (2.5, 2.5),
        ("  10 Days ", 10.0),
    ],
)
def test_parse_duration_known_formats(raw: object, expected: float) -> None:
    assert preprocessing.parse_duration(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["", "unknown", "n/a", None, float("nan"), "several"])
def test_parse_duration_unreadable_becomes_nan(raw: object) -> None:
    assert math.isnan(preprocessing.parse_duration(raw))


# ---------------------------------------------------------------------------
# Temperature and generic number parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("39.5°C", 39.5),
        ("39.5 C", 39.5),
        ("39.5", 39.5),
        ("38,5 C", 38.5),
        (38.2, 38.2),
        ("103 F", (103 - 32) * 5 / 9),
    ],
)
def test_parse_temperature(raw: object, expected: float) -> None:
    assert preprocessing.parse_temperature(raw) == pytest.approx(float(expected))


@pytest.mark.parametrize("raw", ["", "no value", None, float("nan")])
def test_parse_temperature_unreadable_becomes_nan(raw: object) -> None:
    assert math.isnan(preprocessing.parse_temperature(raw))


def test_parse_number_with_units() -> None:
    assert preprocessing.parse_number("12.5 kg") == pytest.approx(12.5)
    assert preprocessing.parse_number(" 42 ") == pytest.approx(42.0)
    assert math.isnan(preprocessing.parse_number("heavy"))


# ---------------------------------------------------------------------------
# Column coercion and cleaning
# ---------------------------------------------------------------------------


def test_coerce_numeric_columns_reports_invalid_entries() -> None:
    frame = pd.DataFrame(
        {
            "Duration": ["3 days", "not recorded", None, "2 weeks"],
            "Body_Temperature": ["39.5 C", "unknown", "38.0 C", "40.0 C"],
        }
    )
    cleaned, reports = preprocessing.coerce_numeric_columns(
        frame, ["Duration", "Body_Temperature"]
    )
    assert cleaned["Duration"].tolist()[0] == 3.0
    assert math.isnan(cleaned["Duration"].tolist()[1])
    assert cleaned["Duration"].tolist()[3] == 14.0

    by_column = {report["column"]: report for report in reports}
    assert by_column["Duration"]["n_invalid"] == 1
    assert by_column["Duration"]["n_missing"] == 1
    assert by_column["Body_Temperature"]["n_invalid"] == 1


def test_clean_feature_frame_produces_numeric_dtypes() -> None:
    features, _ = _synthetic_features(30)
    cleaned = preprocessing.clean_feature_frame(features)
    for column in config.NUMERIC_FEATURES:
        assert pd.api.types.is_float_dtype(cleaned[column]), column
    assert list(cleaned.columns) == config.FEATURE_COLUMNS


def test_clean_categorical_series_strips_and_blanks() -> None:
    series = pd.Series([" Dog ", "", "Cat", None])
    cleaned = preprocessing.clean_categorical_series(series)
    assert cleaned.iloc[0] == "Dog"
    assert pd.isna(cleaned.iloc[1])
    assert cleaned.iloc[2] == "Cat"


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------


def test_preprocessor_expands_and_handles_unseen_categories() -> None:
    features, _ = _synthetic_features(30)
    cleaned = preprocessing.clean_feature_frame(features)
    preprocessor = preprocessing.build_preprocessor(scale_numeric=True)
    transformed = preprocessor.fit_transform(cleaned)

    assert transformed.shape[0] == 30
    assert transformed.shape[1] > len(config.FEATURE_COLUMNS)
    assert np.all(np.isfinite(transformed))

    unseen = cleaned.head(1).copy()
    unseen.loc[:, "Breed"] = "Breed-Never-Seen"
    unseen.loc[:, "Animal_Type"] = "Dragon"
    result = preprocessor.transform(unseen)
    assert result.shape[0] == 1
    assert np.all(np.isfinite(result))


def test_scaler_is_fitted_on_training_data_only() -> None:
    features, target = _synthetic_features(60)
    cleaned = preprocessing.clean_feature_frame(features)
    x_train, x_test, _, _, _ = preprocessing.split_train_test(
        cleaned, target, test_size=0.25, random_state=42
    )

    preprocessor = preprocessing.build_preprocessor(scale_numeric=True)
    preprocessor.fit(x_train)

    scaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]
    train_means = x_train[config.NUMERIC_FEATURES].mean().to_numpy()
    assert np.allclose(scaler.mean_, train_means, atol=1e-8)

    full_means = cleaned[config.NUMERIC_FEATURES].mean().to_numpy()
    assert not np.allclose(scaler.mean_, full_means, atol=1e-8)

    # Transforming the test split must work without refitting anything.
    assert preprocessor.transform(x_test).shape[0] == len(x_test)


def test_pipeline_wraps_preprocessor_and_classifier() -> None:
    from sklearn.tree import DecisionTreeClassifier

    pipeline = preprocessing.build_pipeline(DecisionTreeClassifier(random_state=0))
    assert [name for name, _ in pipeline.steps] == ["preprocessor", "classifier"]


# ---------------------------------------------------------------------------
# Splitting and cross-validation
# ---------------------------------------------------------------------------


def test_split_sizes_and_stratification() -> None:
    features, target = _synthetic_features(90)
    x_train, x_test, y_train, y_test, notes = preprocessing.split_train_test(
        features, target, test_size=0.2, random_state=42
    )
    assert len(x_train) == 72
    assert len(x_test) == 18
    assert notes == []
    assert set(y_train.unique()) == set(y_test.unique())


def test_split_is_reproducible() -> None:
    features, target = _synthetic_features(45)
    first = preprocessing.split_train_test(features, target, random_state=42)
    second = preprocessing.split_train_test(features, target, random_state=42)
    assert first[0].equals(second[0])
    assert first[2].equals(second[2])


def test_split_falls_back_when_a_class_has_one_record() -> None:
    features, target = _synthetic_features(30)
    target = target.copy()
    target.iloc[0] = "VeryRareDisease"
    x_train, x_test, y_train, y_test, notes = preprocessing.split_train_test(
        features, target, test_size=0.2, random_state=42
    )
    assert notes, "the fallback must be reported, not hidden"
    assert len(x_train) + len(x_test) == len(features)


def test_cv_splitter_reduces_folds_for_small_classes() -> None:
    target = pd.Series(["A"] * 20 + ["B"] * 20 + ["C"] * 3)
    splitter, notes = preprocessing.make_cv_splitter(target, folds=5, random_state=42)
    assert splitter is not None
    assert splitter.get_n_splits() == 3
    assert notes


def test_cv_splitter_returns_none_when_impossible() -> None:
    target = pd.Series(["A"] * 10 + ["B"])
    splitter, notes = preprocessing.make_cv_splitter(target, folds=5, random_state=42)
    assert splitter is None
    assert notes

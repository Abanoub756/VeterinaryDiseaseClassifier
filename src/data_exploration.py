"""Exploratory analysis and data-quality checks.

Every function here takes a real dataset frame and returns statistics computed
from it.  Nothing is hardcoded and nothing is invented: if a check cannot be
performed the result says so explicitly.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

import config
from src import preprocessing

__all__ = [
    "numeric_summary",
    "categorical_summary",
    "invalid_numeric_report",
    "unusual_value_report",
    "class_imbalance_report",
    "animal_disease_crosstab",
    "symptom_overlap_report",
    "leakage_report",
    "explore_dataset",
]


def numeric_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for the numeric feature columns (after parsing)."""
    numeric_columns = [c for c in config.NUMERIC_FEATURES if c in frame.columns]
    if not numeric_columns:
        return pd.DataFrame(columns=["feature", "count", "missing", "mean", "std",
                                     "min", "25%", "50%", "75%", "max"])
    cleaned, _ = preprocessing.coerce_numeric_columns(frame, numeric_columns)
    rows = []
    for column in numeric_columns:
        series = cleaned[column]
        rows.append(
            {
                "feature": column,
                "count": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "mean": float(series.mean()) if series.notna().any() else np.nan,
                "std": float(series.std()) if series.notna().sum() > 1 else np.nan,
                "min": float(series.min()) if series.notna().any() else np.nan,
                "25%": float(series.quantile(0.25)) if series.notna().any() else np.nan,
                "50%": float(series.quantile(0.50)) if series.notna().any() else np.nan,
                "75%": float(series.quantile(0.75)) if series.notna().any() else np.nan,
                "max": float(series.max()) if series.notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def categorical_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Cardinality and the most frequent value for each categorical column."""
    rows = []
    for column in config.CATEGORICAL_FEATURES:
        if column not in frame.columns:
            continue
        series = preprocessing.clean_categorical_series(frame[column])
        counts = series.value_counts(dropna=True)
        rows.append(
            {
                "feature": column,
                "unique_values": int(counts.shape[0]),
                "missing": int(series.isna().sum()),
                "most_common": str(counts.index[0]) if not counts.empty else "",
                "most_common_count": int(counts.iloc[0]) if not counts.empty else 0,
            }
        )
    return pd.DataFrame(rows)


def invalid_numeric_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Entries in numeric columns that could not be converted to a number."""
    _, reports = preprocessing.coerce_numeric_columns(frame)
    if not reports:
        return pd.DataFrame(columns=["column", "n_invalid", "n_missing", "invalid_examples"])
    table = pd.DataFrame(reports)
    table["invalid_examples"] = table["invalid_examples"].apply(
        lambda values: ", ".join(str(v) for v in values) if values else ""
    )
    return table


def unusual_value_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Count values outside the plausible clinical ranges in ``config``.

    These are reported, never removed: the ranges are domain hints, not proof
    that a record is wrong.
    """
    cleaned, _ = preprocessing.coerce_numeric_columns(frame)
    rows = []
    for column, (low, high) in config.UNUSUAL_VALUE_RULES.items():
        if column not in cleaned.columns:
            continue
        series = cleaned[column]
        outside = pd.Series(False, index=series.index)
        if low is not None:
            outside |= series < low
        if high is not None:
            outside |= series > high
        rows.append(
            {
                "column": column,
                "plausible_min": low,
                "plausible_max": high,
                "n_outside_range": int(outside.fillna(False).sum()),
                "observed_min": float(series.min()) if series.notna().any() else np.nan,
                "observed_max": float(series.max()) if series.notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def class_imbalance_report(target: pd.Series) -> dict:
    """Distribution of the target classes and the imbalance ratio.

    The imbalance ratio is ``majority count / minority count``; 1.0 means a
    perfectly balanced target.
    """
    counts = target.astype("object").value_counts(dropna=False)
    if counts.empty:
        return {
            "counts": {},
            "percentages": {},
            "n_classes": 0,
            "majority_class": None,
            "majority_count": 0,
            "minority_class": None,
            "minority_count": 0,
            "imbalance_ratio": None,
            "is_imbalanced": None,
        }

    total = int(counts.sum())
    majority_class = str(counts.index[0])
    minority_class = str(counts.index[-1])
    majority_count = int(counts.iloc[0])
    minority_count = int(counts.iloc[-1])
    ratio = float(majority_count / minority_count) if minority_count else None

    return {
        "counts": {str(k): int(v) for k, v in counts.items()},
        "percentages": {str(k): round(float(v) / total * 100, 2) for k, v in counts.items()},
        "n_classes": int(counts.shape[0]),
        "majority_class": majority_class,
        "majority_count": majority_count,
        "minority_class": minority_class,
        "minority_count": minority_count,
        "imbalance_ratio": ratio,
        "is_imbalanced": None if ratio is None else bool(ratio >= 1.5),
        "n_classes_below_5_records": int((counts < 5).sum()),
        "n_classes_below_10_records": int((counts < 10).sum()),
    }


def animal_disease_crosstab(frame: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulation of ``Animal_Type`` against the disease label."""
    if "Animal_Type" not in frame.columns or config.TARGET_COLUMN not in frame.columns:
        return pd.DataFrame()
    table = pd.crosstab(frame["Animal_Type"], frame[config.TARGET_COLUMN])
    return table


def symptom_overlap_report(frame: pd.DataFrame) -> dict:
    """Look for redundancy between the four symptom columns.

    Reported facts:

    * how often the same symptom value is repeated inside one row;
    * how often two symptom columns hold the same value on the same row;
    * how many rows leave all symptom columns empty.

    Redundancy is reported, not removed: the columns are kept because the
    user's specification defines them as inputs.
    """
    symptom_columns = [c for c in config.CATEGORICAL_FEATURES if c.startswith("Symptom_")]
    present = [c for c in symptom_columns if c in frame.columns]
    if not present:
        return {
            "symptom_columns": [],
            "rows_with_repeated_value": 0,
            "pairwise_agreement": {},
            "rows_with_no_symptom": 0,
            "n_rows": int(len(frame)),
        }

    symptoms = frame[present].apply(preprocessing.clean_categorical_series)

    def repeated_in_row(row: pd.Series) -> bool:
        values = [value for value in row.tolist() if pd.notna(value)]
        return len(values) != len(set(values))

    repeated_rows = int(symptoms.apply(repeated_in_row, axis=1).sum())

    pairwise: dict[str, float] = {}
    for i, first in enumerate(present):
        for second in present[i + 1:]:
            both_present = symptoms[first].notna() & symptoms[second].notna()
            if both_present.any():
                agreement = float(
                    (symptoms.loc[both_present, first] == symptoms.loc[both_present, second]).mean()
                )
                pairwise[f"{first} == {second}"] = round(agreement * 100, 2)

    return {
        "symptom_columns": present,
        "rows_with_repeated_value": repeated_rows,
        "pairwise_agreement": pairwise,
        "rows_with_no_symptom": int(symptoms.isna().all(axis=1).sum()),
        "n_rows": int(len(frame)),
    }


def leakage_report(frame: pd.DataFrame) -> dict:
    """Look for signs that the data could leak information.

    Checks exact duplicate rows, identical feature rows carrying different
    labels, and diseases that only ever appear under one animal type (a
    shortcut a model can learn instead of learning clinical patterns).
    """
    target = frame[config.TARGET_COLUMN]
    feature_columns = [c for c in config.FEATURE_COLUMNS if c in frame.columns]

    duplicated_rows = int(frame.duplicated().sum())

    conflicting_labels = 0
    if feature_columns:
        grouped = frame.groupby(feature_columns, dropna=False)[config.TARGET_COLUMN].nunique()
        conflicting_labels = int((grouped > 1).sum())

    crosstab = animal_disease_crosstab(frame)
    single_animal_diseases: list[str] = []
    if not crosstab.empty:
        diseases_per_animal = (crosstab > 0).sum(axis=0)
        single_animal_diseases = [
            str(disease) for disease, n_animals in diseases_per_animal.items() if n_animals == 1
        ]

    return {
        "n_duplicate_rows": duplicated_rows,
        "duplicate_percent": round(duplicated_rows / max(len(frame), 1) * 100, 2),
        "n_feature_combinations_with_conflicting_labels": conflicting_labels,
        "n_diseases_seen_in_one_animal_type": len(single_animal_diseases),
        "diseases_seen_in_one_animal_type": single_animal_diseases[:20],
        "note": (
            "Duplicate rows and single-species diseases are reported, not removed. "
            "Diseases that only occur for one animal type let a model learn the "
            "species instead of the clinical pattern, so per-class recall and the "
            "animal/disease cross-tabulation must be read together."
        ),
    }


def explore_dataset(frame: pd.DataFrame) -> dict:
    """Run every exploratory check and return one structured report."""
    target = frame[config.TARGET_COLUMN]
    animal_counts = frame["Animal_Type"].astype("object").value_counts(dropna=False)
    disease_counts = target.astype("object").value_counts(dropna=False)

    constant_columns = [
        column for column in frame.columns
        if frame[column].nunique(dropna=False) <= 1
    ]

    return {
        "shape": {"n_rows": int(frame.shape[0]), "n_columns": int(frame.shape[1])},
        "columns": list(frame.columns),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing": frame.isna().sum().astype(int).to_dict(),
        "missing_total": int(frame.isna().sum().sum()),
        "duplicates": int(frame.duplicated().sum()),
        "animal_type_distribution": {str(k): int(v) for k, v in animal_counts.items()},
        "disease_distribution": {str(k): int(v) for k, v in disease_counts.items()},
        "n_disease_classes": int(disease_counts.shape[0]),
        "numeric_summary": numeric_summary(frame),
        "categorical_summary": categorical_summary(frame),
        "invalid_numeric": invalid_numeric_report(frame),
        "unusual_values": unusual_value_report(frame),
        "class_imbalance": class_imbalance_report(target),
        "animal_disease_crosstab": animal_disease_crosstab(frame),
        "symptom_overlap": symptom_overlap_report(frame),
        "leakage": leakage_report(frame),
        "constant_columns": constant_columns,
    }

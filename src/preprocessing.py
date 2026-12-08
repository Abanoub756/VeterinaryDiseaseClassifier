"""Cleaning and preprocessing for the veterinary disease dataset.

Two responsibilities:

1. **Value parsing** - turn human readable entries such as ``"2 weeks"``,
   ``"39.5 C"`` or ``"12.5 kg"`` into numbers.
2. **scikit-learn preprocessing** - build the ``ColumnTransformer`` that
   imputes, one-hot encodes and (optionally) scales the features, plus the
   train/test split and cross-validation helpers.

Everything here is fitted on training data only.  Callers must pass the
training split to :func:`build_preprocessor`; the returned transformer is then
applied unchanged to the test set, which is what prevents data leakage.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

__all__ = [
    "parse_duration",
    "parse_temperature",
    "parse_number",
    "coerce_numeric_columns",
    "clean_categorical_series",
    "clean_feature_frame",
    "make_one_hot_encoder",
    "build_preprocessor",
    "build_pipeline",
    "split_train_test",
    "make_cv_splitter",
    "NumericCoercionReport",
]

_NUMBER_PATTERN = re.compile(r"[-+]?\d+(?:[.,]\d+)?")

_DURATION_FACTORS = (
    # (keyword, multiplier to days)
    ("week", 7.0),
    ("wk", 7.0),
    ("month", 30.0),
    ("year", 365.0),
    ("hour", 1.0 / 24.0),
    ("hr", 1.0 / 24.0),
    ("day", 1.0),
)


class NumericCoercionReport:
    """Small container describing what happened while converting a column."""

    def __init__(self, column: str, invalid_examples: list[str], n_invalid: int, n_missing: int):
        self.column = column
        self.invalid_examples = invalid_examples
        self.n_invalid = n_invalid
        self.n_missing = n_missing

    def as_dict(self) -> dict:
        return {
            "column": self.column,
            "n_invalid": self.n_invalid,
            "n_missing": self.n_missing,
            "invalid_examples": self.invalid_examples,
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"NumericCoercionReport(column={self.column!r}, n_invalid={self.n_invalid}, "
            f"n_missing={self.n_missing})"
        )


# ---------------------------------------------------------------------------
# Value parsing
# ---------------------------------------------------------------------------


def _first_number(text: str) -> float | None:
    """Return the first number found in ``text`` or ``None``."""
    match = _NUMBER_PATTERN.search(text)
    if match is None:
        return None
    try:
        return float(match.group(0).replace(",", "."))
    except ValueError:  # pragma: no cover - regex already guarantees a number
        return None


def parse_duration(value: object) -> float:
    """Convert a duration entry to a number of days.

    Examples
    --------
    >>> parse_duration("3 days")
    3.0
    >>> parse_duration("1 week")
    7.0
    >>> parse_duration("2 weeks")
    14.0
    >>> parse_duration("48 hours")
    2.0

    A bare number is treated as days.  Values that cannot be interpreted
    return ``nan`` so the imputer can handle them instead of the row being
    silently dropped.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null", "na", "-"}:
        return float("nan")

    number = _first_number(text)
    if number is None:
        return float("nan")

    for keyword, factor in _DURATION_FACTORS:
        if keyword in text:
            return float(number * factor)
    return float(number)  # no unit given: assume days


def parse_temperature(value: object) -> float:
    """Convert a body-temperature entry to degrees Celsius.

    Handles ``"39.5 C"``, ``"39.5°C"``, ``"39.5"`` and Fahrenheit entries such
    as ``"103 F"`` (converted to Celsius).  Anything unreadable becomes
    ``nan``.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null", "na", "-"}:
        return float("nan")

    number = _first_number(text)
    if number is None:
        return float("nan")

    # A temperature expressed in Fahrenheit is converted so the column keeps a
    # single unit.  "f" only counts as a unit marker when it follows the number.
    if "f" in text and "c" not in text:
        return float((number - 32.0) * 5.0 / 9.0)
    return float(number)


def parse_number(value: object) -> float:
    """Convert a numeric entry that may carry units, e.g. ``"12.5 kg"``."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null", "na", "-"}:
        return float("nan")
    number = _first_number(text)
    return float("nan") if number is None else float(number)


_PARSERS = {
    "Duration": parse_duration,
    "Body_Temperature": parse_temperature,
}


def coerce_numeric_columns(
    frame: pd.DataFrame,
    columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Convert the numeric feature columns to floats.

    Returns the cleaned copy and a list of per-column reports describing how
    many entries were already missing and how many could not be interpreted.
    """
    numeric_columns = list(columns) if columns is not None else list(config.NUMERIC_FEATURES)
    cleaned = frame.copy()
    reports: list[dict] = []

    for column in numeric_columns:
        if column not in cleaned.columns:
            continue
        original = cleaned[column]
        parser = _PARSERS.get(column, parse_number)
        converted = original.map(parser).astype("float64")

        was_present = original.notna() & (original.astype("string").str.strip() != "")
        invalid_mask = was_present & converted.isna()
        invalid_examples = (
            original[invalid_mask].astype(str).drop_duplicates().head(5).tolist()
        )
        reports.append(
            NumericCoercionReport(
                column=column,
                invalid_examples=invalid_examples,
                n_invalid=int(invalid_mask.sum()),
                n_missing=int(original.isna().sum()),
            ).as_dict()
        )
        cleaned[column] = converted

    return cleaned, reports


def _clean_categorical(series: pd.Series) -> pd.Series:
    """Strip whitespace, turn empty strings into missing values."""
    cleaned = series.astype("object").map(
        lambda value: value.strip() if isinstance(value, str) else value
    )
    return cleaned.replace({"": np.nan, "nan": np.nan})


def clean_categorical_series(series: pd.Series) -> pd.Series:
    """Public helper: strip whitespace and turn empty strings into missing."""
    return _clean_categorical(series)


def clean_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply every value-level cleaning step to a feature frame.

    Used both for the dataset and for the single row built by the prediction
    interface, so training and prediction always see the same treatment.
    """
    cleaned = frame.copy()

    numeric_present = [c for c in config.NUMERIC_FEATURES if c in cleaned.columns]
    if numeric_present:
        cleaned, _ = coerce_numeric_columns(cleaned, numeric_present)

    for column in config.CATEGORICAL_FEATURES:
        if column in cleaned.columns:
            cleaned[column] = _clean_categorical(cleaned[column])

    ordered = [c for c in config.FEATURE_COLUMNS if c in cleaned.columns]
    return cleaned.loc[:, ordered]


# ---------------------------------------------------------------------------
# scikit-learn building blocks
# ---------------------------------------------------------------------------


def make_one_hot_encoder() -> OneHotEncoder:
    """Return a dense ``OneHotEncoder`` that ignores unseen categories.

    ``sparse_output`` exists from scikit-learn 1.2; older versions use
    ``sparse``.  Both are tried so the project works on either version
    without installing or upgrading anything.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - only on scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build the column transformer used before every classifier.

    * numeric columns: median imputation, then optional standardisation;
    * categorical columns: most-frequent imputation, then one-hot encoding
      with ``handle_unknown="ignore"`` so unseen categories never crash a
      prediction.

    The transformer is unfitted; fitting it is the caller's job and must
    happen on training data only.
    """
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(config.NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(config.CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(estimator: object, scale_numeric: bool = True) -> Pipeline:
    """Wrap an estimator in a pipeline with the shared preprocessing steps."""
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("classifier", estimator),
        ]
    )


# ---------------------------------------------------------------------------
# Splitting and cross-validation
# ---------------------------------------------------------------------------


def split_train_test(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float | None = None,
    random_state: int | None = None,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Split into training and test sets, stratifying when it is safe.

    Returns ``(X_train, X_test, y_train, y_test, notes)``.  ``notes`` records
    every situation where stratification had to be skipped, so the limitation
    can be reported instead of hidden.
    """
    test_fraction = config.TEST_SIZE if test_size is None else test_size
    seed = config.RANDOM_SEED if random_state is None else random_state
    notes: list[str] = []

    stratify_values = None
    if stratify:
        counts = target.value_counts()
        if counts.empty:
            notes.append("The target column is empty; the split is not stratified.")
        elif counts.min() < 2:
            rare = ", ".join(str(label) for label in counts[counts < 2].index[:5])
            notes.append(
                "Stratified splitting was skipped because some classes have fewer "
                f"than two records ({rare}). The split is random instead."
            )
        else:
            stratify_values = target
    else:
        notes.append("Stratified splitting was disabled by the caller.")

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=test_fraction,
            random_state=seed,
            stratify=stratify_values,
        )
    except ValueError as exc:
        # For example when a class has exactly one member and stratify was
        # still requested by another caller.
        notes.append(
            "Stratified splitting failed and a plain random split was used instead. "
            f"Details: {exc}"
        )
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=test_fraction,
            random_state=seed,
            stratify=None,
        )

    return x_train, x_test, y_train, y_test, notes


def make_cv_splitter(
    target: pd.Series,
    folds: int | None = None,
    random_state: int | None = None,
) -> tuple[object | None, list[str]]:
    """Return a cross-validation splitter that is safe for the given target.

    ``None`` means cross-validation is not possible (too few samples), in
    which case models are trained without hyper-parameter search.
    """
    n_folds = config.CV_FOLDS if folds is None else folds
    seed = config.RANDOM_SEED if random_state is None else random_state
    notes: list[str] = []

    counts = target.value_counts()
    if counts.empty:
        return None, ["The target column is empty; cross-validation is not possible."]

    n_samples = int(counts.sum())
    smallest_class = int(counts.min())
    usable_folds = min(n_folds, n_samples, smallest_class)

    if usable_folds < 2:
        notes.append(
            "Cross-validation was skipped: at least one class has fewer than two "
            "records, so no fold could contain every class."
        )
        return None, notes

    if usable_folds < n_folds:
        notes.append(
            f"Cross-validation folds were reduced from {n_folds} to {usable_folds} "
            f"because the smallest class has only {smallest_class} records."
        )

    return StratifiedKFold(n_splits=usable_folds, shuffle=True, random_state=seed), notes


def make_kfold_splitter(
    n_samples: int,
    folds: int = 5,
    random_state: int = config.RANDOM_SEED,
) -> object | None:
    """Plain K-fold splitter, used only when the target cannot be stratified."""
    usable = min(folds, n_samples)
    if usable < 2:
        return None
    return KFold(n_splits=usable, shuffle=True, random_state=random_state)


def describe_feature_matrix(preprocessor: ColumnTransformer, columns: Iterable[str]) -> dict:
    """Describe the fitted feature space (used in reports and the app)."""
    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:  # pragma: no cover - only if the transformer is unfitted
        names = []
    return {
        "input_columns": list(columns),
        "n_output_features": len(names),
        "output_feature_names": names,
    }

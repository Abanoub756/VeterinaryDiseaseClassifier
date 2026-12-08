"""Loading and validating the veterinary disease dataset.

The module never hardcodes dataset statistics: everything it reports is
computed from the CSV that is actually on disk.  It is also the single place
that produces the friendly "your path is wrong" message used by the app.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

import config
from src import preprocessing

__all__ = [
    "DatasetError",
    "DatasetNotFoundError",
    "DatasetValidationError",
    "resolve_dataset_path",
    "load_dataset",
    "validate_columns",
    "require_valid_columns",
    "get_feature_target",
    "missing_value_table",
    "duplicate_row_count",
    "dataset_summary",
    "dataset_help_text",
]


class DatasetError(Exception):
    """Base class for every dataset related problem."""


class DatasetNotFoundError(DatasetError):
    """Raised when the configured CSV file does not exist or cannot be read."""


class DatasetValidationError(DatasetError):
    """Raised when the CSV file exists but its columns do not match the schema."""


# ---------------------------------------------------------------------------
# Path handling
# ---------------------------------------------------------------------------


def resolve_dataset_path(path: str | Path | None = None) -> Path:
    """Return the dataset path as an absolute :class:`pathlib.Path`.

    ``None`` means "use the path configured in ``config.py``".  Relative paths
    are resolved against the project root, never against the current working
    directory, so the app behaves the same however it is launched.
    """
    candidate = Path(path) if path is not None else Path(config.DATASET_PATH)
    candidate = candidate.expanduser()
    if not candidate.is_absolute():
        candidate = (config.PROJECT_ROOT / candidate).resolve()
    return candidate


def dataset_help_text(path: str | Path | None = None) -> str:
    """Return a multi-line explanation of how to fix a wrong dataset path."""
    resolved = resolve_dataset_path(path)
    return (
        f"The dataset file could not be found:\n"
        f"    {resolved}\n"
        "\n"
        "How to fix it:\n"
        "  1. Open config.py in the project root.\n"
        "  2. Set DATASET_PATH to the full path of your CSV file, for example:\n"
        '         DATASET_PATH = Path(r"D:\\your\\folder\\cleaned_animal_disease_prediction.csv")\n'
        "  3. Keep the r\"...\" prefix so Windows backslashes are read literally,\n"
        "     and keep the quotes so folder names containing spaces work.\n"
        "  4. Save the file and reload this page.\n"
        "\n"
        "You can also type another path in the sidebar of the Streamlit app.\n"
        "The file is only read: it is never moved, renamed or modified."
    )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Read the dataset CSV and return it as a :class:`pandas.DataFrame`.

    Parameters
    ----------
    path:
        Optional override for ``config.DATASET_PATH``.

    Raises
    ------
    DatasetNotFoundError
        If the file is missing, is a directory, is empty or cannot be decoded.
    DatasetValidationError
        If required columns are missing (see :func:`require_valid_columns`).
    """
    resolved = resolve_dataset_path(path)

    if not resolved.exists():
        raise DatasetNotFoundError(dataset_help_text(resolved))
    if resolved.is_dir():
        raise DatasetNotFoundError(
            f"The configured path is a folder, not a CSV file:\n    {resolved}\n\n"
            + dataset_help_text(resolved)
        )

    last_error: Exception | None = None
    for encoding in config.CSV_ENCODINGS:
        try:
            frame = pd.read_csv(resolved, encoding=encoding)
            break
        except UnicodeDecodeError as exc:      # try the next encoding
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DatasetNotFoundError(
                f"The CSV file is empty:\n    {resolved}\n\n" + dataset_help_text(resolved)
            ) from exc
        except pd.errors.ParserError as exc:
            raise DatasetError(
                f"The CSV file could not be parsed:\n    {resolved}\n\n"
                f"Details: {exc}\n"
                "Check that the file is a comma-separated text file and that it is not "
                "currently open with a lock in another program."
            ) from exc
        except OSError as exc:
            raise DatasetNotFoundError(
                f"The CSV file could not be opened:\n    {resolved}\n\n"
                f"Details: {exc}\n"
                "Close the file in Excel if it is open, then try again."
            ) from exc
    else:
        raise DatasetError(
            f"The CSV file could not be decoded with any of these encodings "
            f"({', '.join(config.CSV_ENCODINGS)}):\n    {resolved}\n\n"
            f"Last error: {last_error}"
        )

    if frame.empty:
        raise DatasetError(
            f"The CSV file contains no data rows:\n    {resolved}\n\n"
            "Check that the file is the complete dataset and not only a header."
        )

    frame.columns = [str(column).strip() for column in frame.columns]
    require_valid_columns(frame)
    return frame


def validate_columns(
    frame: pd.DataFrame,
    required: Iterable[str] | None = None,
) -> dict:
    """Compare the frame's columns with the documented schema.

    Returns a dictionary with ``missing`` columns, ``unexpected`` columns and
    a boolean ``in_documented_order`` flag.  Nothing is raised here so the app
    can show the report instead of crashing.
    """
    required_columns = list(required) if required is not None else list(config.DATASET_COLUMNS)
    present = list(frame.columns)
    missing = [column for column in required_columns if column not in present]
    unexpected = [column for column in present if column not in required_columns]
    expected_present = [column for column in required_columns if column in present]
    return {
        "missing": missing,
        "unexpected": unexpected,
        "in_documented_order": present == required_columns,
        "n_columns": len(present),
        "expected_columns": expected_present,
    }


def require_valid_columns(frame: pd.DataFrame) -> None:
    """Raise :class:`DatasetValidationError` when required columns are absent."""
    report = validate_columns(frame)
    if not report["missing"]:
        return
    missing = ", ".join(report["missing"])
    unexpected = ", ".join(report["unexpected"]) if report["unexpected"] else "none"
    raise DatasetValidationError(
        "The CSV file does not match the expected dataset schema.\n\n"
        f"Missing columns ({len(report['missing'])}): {missing}\n"
        f"Unexpected columns: {unexpected}\n\n"
        f"Expected {len(config.DATASET_COLUMNS)} columns: "
        f"{', '.join(config.DATASET_COLUMNS)}.\n"
        "Check that you selected the cleaned dataset file and that its header row "
        "was not modified."
    )


# ---------------------------------------------------------------------------
# Feature / target helpers
# ---------------------------------------------------------------------------


def get_feature_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split the frame into model inputs ``X`` and the target ``y``.

    ``Disease_Prediction`` is removed from ``X`` so it can never leak into the
    features.  Column order follows the dataset order defined in ``config``.
    """
    require_valid_columns(frame)
    features = frame.loc[:, config.FEATURE_COLUMNS].copy()
    target = frame[config.TARGET_COLUMN].copy()
    return features, target


def missing_value_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Return per-column counts and percentages of missing values."""
    counts = frame.isna().sum()
    table = pd.DataFrame(
        {
            "column": counts.index,
            "missing": counts.to_numpy(dtype=int),
            "percent_missing": (counts / max(len(frame), 1) * 100).round(2).to_numpy(),
            "dtype": [str(dtype) for dtype in frame.dtypes],
        }
    )
    return table.sort_values("missing", ascending=False, ignore_index=True)


def duplicate_row_count(frame: pd.DataFrame) -> int:
    """Number of fully duplicated rows (identical in every column)."""
    return int(frame.duplicated().sum())


def dataset_summary(frame: pd.DataFrame) -> dict:
    """Collect the headline facts about the loaded dataset.

    Every value is computed from ``frame``; nothing is hardcoded.
    """
    target = frame[config.TARGET_COLUMN]
    animal_counts = frame["Animal_Type"].astype("object").value_counts(dropna=False)
    disease_counts = target.astype("object").value_counts(dropna=False)
    numeric_columns = [c for c in config.NUMERIC_FEATURES if c in frame.columns]

    numeric_ranges: dict[str, dict] = {}
    if numeric_columns:
        parsed, _ = preprocessing.coerce_numeric_columns(frame, numeric_columns)
    else:
        parsed = frame
    for column in numeric_columns:
        series = parsed[column]
        if series.notna().any():
            numeric_ranges[column] = {
                "min": float(series.min()),
                "max": float(series.max()),
                "mean": float(series.mean()),
                "missing": int(series.isna().sum()),
            }
        else:
            numeric_ranges[column] = {"min": None, "max": None, "mean": None,
                                     "missing": int(series.isna().sum())}

    return {
        "path": str(resolve_dataset_path()),
        "n_records": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "n_feature_columns": len(config.FEATURE_COLUMNS),
        "n_missing_cells": int(frame.isna().sum().sum()),
        "columns_with_missing": [c for c in frame.columns if frame[c].isna().any()],
        "n_duplicate_rows": duplicate_row_count(frame),
        "animal_types": sorted(str(a) for a in animal_counts.index.dropna().unique()),
        "animal_type_counts": {str(k): int(v) for k, v in animal_counts.items()},
        "n_disease_classes": int(disease_counts.shape[0]),
        "disease_counts": {str(k): int(v) for k, v in disease_counts.items()},
        "numeric_ranges": numeric_ranges,
    }

"""Tests for the dataset loader, schema validation and summary helpers.

The fixtures written here are tiny synthetic tables created only to exercise
the code. They are not real dataset records and are never presented as
experimental results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src import data_loader  # noqa: E402


def _row(index: int) -> dict:
    """Build one synthetic, schema-complete row."""
    animal = ["Dog", "Cat", "Cow", "Horse"][index % 4]
    disease = ["Healthy", "Infection", "Lameness"][index % 3]
    return {
        "Animal_Type": animal,
        "Breed": f"Breed{index % 5}",
        "Age": index % 12,
        "Gender": ["Male", "Female"][index % 2],
        "Weight": 5.0 + (index % 7) * 2.5,
        "Symptom_1": ["Coughing", "Vomiting", "None", "Lameness"][index % 4],
        "Symptom_2": ["Fever", "None", "Diarrhea", "None"][index % 4],
        "Symptom_3": "None",
        "Symptom_4": "None",
        "Duration": ["3 days", "1 week", "2 weeks", "5"][index % 4],
        "Appetite_Loss": ["Yes", "No"][index % 2],
        "Vomiting": ["No", "Yes"][index % 2],
        "Diarrhea": "No",
        "Coughing": "No",
        "Labored_Breathing": "No",
        "Lameness": "No",
        "Skin_Lesions": "No",
        "Nasal_Discharge": "No",
        "Eye_Discharge": "No",
        "Body_Temperature": ["38.5 C", "39.5°C", "40.1", "37.9 C"][index % 4],
        "Heart_Rate": 70 + (index % 20),
        "Disease_Prediction": disease,
    }


def _write_csv(path: Path, n_rows: int = 24, bom: bool = False) -> Path:
    frame = pd.DataFrame([_row(i) for i in range(n_rows)], columns=config.DATASET_COLUMNS)
    text = frame.to_csv(index=False)
    if bom:
        path.write_text("\ufeff" + text, encoding="utf-8")
    else:
        path.write_text(text, encoding="utf-8")
    return path


def test_missing_file_raises_helpful_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(data_loader.DatasetNotFoundError) as excinfo:
        data_loader.load_dataset(missing)
    message = str(excinfo.value)
    assert str(missing) in message
    assert "config.py" in message
    assert "DATASET_PATH" in message


def test_directory_path_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(data_loader.DatasetNotFoundError):
        data_loader.load_dataset(tmp_path)


def test_load_valid_csv(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "dataset.csv", n_rows=24)
    frame = data_loader.load_dataset(path)
    assert frame.shape == (24, 22)
    assert list(frame.columns) == config.DATASET_COLUMNS


def test_load_handles_utf8_bom(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "bom.csv", n_rows=8, bom=True)
    frame = data_loader.load_dataset(path)
    assert frame.columns[0] == "Animal_Type"
    assert "Disease_Prediction" in frame.columns


def test_validate_columns_reports_missing_column(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "dataset.csv", n_rows=6)
    frame = pd.read_csv(path).drop(columns=["Heart_Rate"])
    report = data_loader.validate_columns(frame)
    assert report["missing"] == ["Heart_Rate"]
    assert report["in_documented_order"] is False
    with pytest.raises(data_loader.DatasetValidationError):
        data_loader.require_valid_columns(frame)


def test_validate_columns_reports_unexpected_column() -> None:
    frame = pd.DataFrame([_row(i) for i in range(3)], columns=config.DATASET_COLUMNS)
    frame["Extra_Column"] = 1
    report = data_loader.validate_columns(frame)
    assert report["missing"] == []
    assert report["unexpected"] == ["Extra_Column"]
    data_loader.require_valid_columns(frame)  # must not raise


def test_empty_csv_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(data_loader.DatasetError):
        data_loader.load_dataset(path)


def test_header_only_csv_raises(tmp_path: Path) -> None:
    path = tmp_path / "header.csv"
    pd.DataFrame(columns=config.DATASET_COLUMNS).to_csv(path, index=False)
    with pytest.raises(data_loader.DatasetError):
        data_loader.load_dataset(path)


def test_get_feature_target_excludes_target(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "dataset.csv", n_rows=12)
    frame = data_loader.load_dataset(path)
    features, target = data_loader.get_feature_target(frame)
    assert config.TARGET_COLUMN not in features.columns
    assert list(features.columns) == config.FEATURE_COLUMNS
    assert len(features) == len(target) == 12
    assert set(target.unique()) == {"Healthy", "Infection", "Lameness"}


def test_dataset_summary_counts_real_values(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "dataset.csv", n_rows=12)
    frame = data_loader.load_dataset(path)
    summary = data_loader.dataset_summary(frame)
    assert summary["n_records"] == 12
    assert summary["n_columns"] == 22
    assert summary["n_feature_columns"] == 21
    assert summary["n_disease_classes"] == 3
    assert summary["animal_types"] == ["Cat", "Cow", "Dog", "Horse"]
    assert sum(summary["disease_counts"].values()) == 12
    assert summary["n_duplicate_rows"] == 0


def test_duplicate_detection(tmp_path: Path) -> None:
    frame = pd.DataFrame([_row(i) for i in range(6)], columns=config.DATASET_COLUMNS)
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    path = tmp_path / "dupes.csv"
    frame.to_csv(path, index=False)
    loaded = data_loader.load_dataset(path)
    assert data_loader.duplicate_row_count(loaded) == 1


def test_missing_value_table(tmp_path: Path) -> None:
    frame = pd.DataFrame([_row(i) for i in range(4)], columns=config.DATASET_COLUMNS)
    frame.loc[0, "Weight"] = None
    frame.loc[1, "Weight"] = None
    path = tmp_path / "missing.csv"
    frame.to_csv(path, index=False)
    loaded = data_loader.load_dataset(path)
    table = data_loader.missing_value_table(loaded)
    weight_row = table.loc[table["column"] == "Weight"].iloc[0]
    assert weight_row["missing"] == 2
    assert weight_row["percent_missing"] == 50.0


def test_resolve_relative_path_uses_project_root() -> None:
    resolved = data_loader.resolve_dataset_path("data/example.csv")
    assert resolved.is_absolute()
    assert resolved.parent == (config.PROJECT_ROOT / "data")

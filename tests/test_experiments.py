"""Tests for the end-to-end experiment pipeline, its persistence and reproducibility.

The CSV written here is a small synthetic table produced only for testing the
software. It is not the real dataset and its scores mean nothing.
"""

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
from src import data_loader, experiments  # noqa: E402


def _synthetic_frame(n_per_class: int = 20, seed: int = 3) -> pd.DataFrame:
    """Build a balanced synthetic dataset with the documented 22 columns."""
    rng = np.random.default_rng(seed)
    diseases = ["Healthy", "Infection", "Lameness"]
    animals = ["Dog", "Cat", "Cow"]
    rows = []
    for class_index, disease in enumerate(diseases):
        for index in range(n_per_class):
            rows.append(
                {
                    "Animal_Type": animals[(class_index + index) % 3],
                    "Breed": f"Breed{index % 4}",
                    "Age": int(rng.integers(1, 12)),
                    "Gender": ["Male", "Female"][index % 2],
                    "Weight": float(rng.integers(5, 60)),
                    "Symptom_1": ["Coughing", "Vomiting", "None"][(class_index + index) % 3],
                    "Symptom_2": ["Fever", "None"][index % 2],
                    "Symptom_3": "None",
                    "Symptom_4": "None",
                    "Duration": ["3 days", "1 week", "2 weeks"][index % 3],
                    "Appetite_Loss": ["Yes", "No"][(class_index + index) % 2],
                    "Vomiting": "No",
                    "Diarrhea": ["No", "Yes"][class_index % 2],
                    "Coughing": ["Yes", "No"][index % 2],
                    "Labored_Breathing": "No",
                    "Lameness": ["No", "Yes"][class_index % 2],
                    "Skin_Lesions": "No",
                    "Nasal_Discharge": "No",
                    "Eye_Discharge": "No",
                    "Body_Temperature": f"{38.0 + class_index * 0.8 + rng.random():.1f} C",
                    "Heart_Rate": int(70 + class_index * 10 + rng.integers(0, 10)),
                    "Disease_Prediction": disease,
                }
            )
    return pd.DataFrame(rows, columns=config.DATASET_COLUMNS)


@pytest.fixture()
def dataset_path(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.csv"
    _synthetic_frame().to_csv(path, index=False)
    return path


def _settings(**overrides) -> config.ExperimentSettings:
    base = {
        "random_seed": 42,
        "test_size": 0.25,
        "cv_folds": 2,
        "tune_hyperparameters": True,
        "fast_mode": True,
        "n_jobs": 1,
    }
    base.update(overrides)
    return config.ExperimentSettings(**base)


def test_run_experiment_end_to_end(dataset_path: Path, tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"

    results = experiments.run_experiment(
        dataset_path,
        settings=_settings(),
        save=True,
        results_dir=results_dir,
        models_dir=models_dir,
    )

    assert set(results.models) == set(config.MODEL_NAMES)
    assert len(results.metrics) == len(config.MODEL_NAMES)
    assert results.has_results
    assert results.best_model in config.MODEL_NAMES
    assert results.split_info["n_train"] + results.split_info["n_test"] == 60
    assert results.fingerprint["exists"] is True
    assert results.fingerprint["size_bytes"] > 0

    for name in config.MODEL_NAMES:
        report = results.reports[name]
        assert 0.0 <= report["accuracy"] <= 1.0
        assert report["n_test_samples"] == results.split_info["n_test"]
        assert np.asarray(report["confusion_matrix"]).shape == (3, 3)

    assert (results_dir / config.METRICS_TABLE_PATH.name).exists()
    assert (results_dir / config.EXPERIMENT_RESULTS_PATH.name).exists()
    assert (models_dir / config.MODEL_BUNDLE_PATH.name).exists()
    assert not results.per_class.empty


def test_saved_experiment_reloads_and_predicts_identically(
    dataset_path: Path, tmp_path: Path
) -> None:
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"
    settings = _settings()

    results = experiments.run_experiment(
        dataset_path, settings=settings, save=True,
        results_dir=results_dir, models_dir=models_dir,
    )

    fingerprint = experiments.dataset_fingerprint(dataset_path)
    reloaded, reason = experiments.load_saved_experiment(
        models_dir=models_dir,
        expected={"fingerprint": fingerprint, "settings": settings.to_dict()},
    )

    assert reloaded is not None, reason
    assert set(reloaded.models) == set(results.models)
    assert reloaded.metrics["accuracy"].tolist() == pytest.approx(
        results.metrics["accuracy"].tolist()
    )

    features, _ = data_loader.get_feature_target(data_loader.load_dataset(dataset_path))
    sample = features.head(5)
    for name in config.MODEL_NAMES:
        assert np.array_equal(
            reloaded.models[name].predict(sample), results.models[name].predict(sample)
        ), name


def test_saved_experiment_is_rejected_for_a_changed_dataset(
    dataset_path: Path, tmp_path: Path
) -> None:
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"
    settings = _settings()
    experiments.run_experiment(
        dataset_path, settings=settings, save=True,
        results_dir=results_dir, models_dir=models_dir,
    )

    stale_fingerprint = {"size_bytes": 1, "modified": "1999-01-01T00:00:00"}
    reloaded, reason = experiments.load_saved_experiment(
        models_dir=models_dir,
        expected={"fingerprint": stale_fingerprint, "settings": settings.to_dict()},
    )
    assert reloaded is None
    assert "dataset" in reason.lower()


def test_saved_experiment_is_rejected_for_different_settings(
    dataset_path: Path, tmp_path: Path
) -> None:
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"
    experiments.run_experiment(
        dataset_path, settings=_settings(), save=True,
        results_dir=results_dir, models_dir=models_dir,
    )

    fingerprint = experiments.dataset_fingerprint(dataset_path)
    reloaded, reason = experiments.load_saved_experiment(
        models_dir=models_dir,
        expected={"fingerprint": fingerprint, "settings": _settings(random_seed=7).to_dict()},
    )
    assert reloaded is None
    assert "settings" in reason.lower()


def test_missing_bundle_is_reported(tmp_path: Path) -> None:
    reloaded, reason = experiments.load_saved_experiment(models_dir=tmp_path / "empty")
    assert reloaded is None
    assert "no trained models" in reason.lower()


def test_missing_dataset_raises(tmp_path: Path) -> None:
    with pytest.raises(data_loader.DatasetNotFoundError):
        experiments.run_experiment(tmp_path / "missing.csv", settings=_settings(), save=False)


def test_experiment_is_reproducible(dataset_path: Path, tmp_path: Path) -> None:
    settings = _settings(tune_hyperparameters=False)
    first = experiments.run_experiment(
        dataset_path, settings=settings, save=False,
        results_dir=tmp_path / "r1", models_dir=tmp_path / "m1",
    )
    second = experiments.run_experiment(
        dataset_path, settings=settings, save=False,
        results_dir=tmp_path / "r2", models_dir=tmp_path / "m2",
    )

    assert first.metrics["accuracy"].tolist() == pytest.approx(second.metrics["accuracy"].tolist())
    assert first.best_model == second.best_model
    assert first.split_info == second.split_info


def test_reuse_saved_skips_retraining(dataset_path: Path, tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"
    settings = _settings()

    first = experiments.run_experiment(
        dataset_path, settings=settings, save=True,
        results_dir=results_dir, models_dir=models_dir,
    )
    second = experiments.run_experiment(
        dataset_path, settings=settings, save=False, reuse_saved=True,
        results_dir=results_dir, models_dir=models_dir,
    )

    assert second.created_at == first.created_at
    assert any("saved experiment" in note for note in second.notes)


def test_training_notes_record_split_and_cv_decisions(
    dataset_path: Path, tmp_path: Path
) -> None:
    results = experiments.run_experiment(
        dataset_path, settings=_settings(), save=False,
        results_dir=tmp_path / "results", models_dir=tmp_path / "models",
    )
    assert results.settings["random_seed"] == 42
    assert results.split_info["test_size"] == 0.25
    assert isinstance(results.notes, list)

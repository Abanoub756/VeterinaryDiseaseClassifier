"""Tests that all six classifiers fit, predict and expose probabilities safely.

Synthetic data only: these rows exist to check shapes and finiteness, not to
measure real performance.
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
from src import model_training, preprocessing  # noqa: E402


def _synthetic_dataset(n_per_class: int = 30, seed: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    """Balanced synthetic dataset with a learnable but noisy signal."""
    rng = np.random.default_rng(seed)
    diseases = ["Healthy", "Infection", "Lameness"]
    animals = ["Dog", "Cat", "Cow"]
    rows = []
    labels = []
    for class_index, disease in enumerate(diseases):
        for index in range(n_per_class):
            rows.append(
                {
                    "Animal_Type": animals[(class_index + index) % 3],
                    "Breed": f"Breed{index % 4}",
                    "Age": float(rng.integers(1, 12)),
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
                    "Body_Temperature": float(38.0 + class_index * 0.8 + rng.random()),
                    "Heart_Rate": float(70 + class_index * 10 + rng.integers(0, 10)),
                }
            )
            labels.append(disease)
    features = pd.DataFrame(rows, columns=config.FEATURE_COLUMNS)
    target = pd.Series(labels, name=config.TARGET_COLUMN)
    return features, target


@pytest.fixture(scope="module")
def split_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    features, target = _synthetic_dataset()
    cleaned = preprocessing.clean_feature_frame(features)
    x_train, x_test, y_train, y_test, _ = preprocessing.split_train_test(
        cleaned, target, test_size=0.25, random_state=42
    )
    return x_train, x_test, y_train, y_test


def test_specs_cover_all_configured_models() -> None:
    specs = model_training.get_model_specs(random_seed=42)
    assert list(specs) == config.MODEL_NAMES
    for name, spec in specs.items():
        assert spec.pipeline is not None, name
        assert isinstance(spec.param_grid, dict)


@pytest.mark.parametrize("model_name", config.MODEL_NAMES)
def test_each_model_fits_and_predicts(model_name: str, split_data) -> None:
    x_train, x_test, y_train, y_test = split_data
    spec = model_training.get_model_specs(random_seed=42)[model_name]

    spec.pipeline.fit(x_train, y_train)
    predictions = spec.pipeline.predict(x_test)

    assert predictions.shape == (len(x_test),)
    assert set(np.unique(predictions)).issubset(set(y_train.unique()))

    if spec.supports_probability:
        probabilities = spec.pipeline.predict_proba(x_test)
        assert probabilities.shape == (len(x_test), len(np.unique(y_train)))
        assert np.all(np.isfinite(probabilities))
        assert np.all(probabilities >= -1e-9)
        assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize("model_name", config.MODEL_NAMES)
def test_unseen_categories_do_not_crash(model_name: str, split_data) -> None:
    x_train, _, y_train, _ = split_data
    spec = model_training.get_model_specs(random_seed=42)[model_name]
    spec.pipeline.fit(x_train, y_train)

    unseen = x_train.head(1).copy()
    unseen.loc[:, "Breed"] = "BreedNeverSeen"
    unseen.loc[:, "Animal_Type"] = "Unicorn"
    prediction = spec.pipeline.predict(unseen)
    assert prediction.shape == (1,)


def test_tune_and_fit_model_returns_search_results(split_data) -> None:
    x_train, x_test, y_train, _ = split_data
    specs = model_training.get_model_specs(
        random_seed=42,
        param_grids={"K-Nearest Neighbors": {"classifier__n_neighbors": [3, 5]}},
    )
    splitter, _ = preprocessing.make_cv_splitter(y_train, folds=3, random_state=42)

    result = model_training.tune_and_fit_model(
        specs["K-Nearest Neighbors"],
        x_train,
        y_train,
        cv_splitter=splitter,
        scoring="f1_macro",
        n_jobs=1,
        tune=True,
    )

    assert result.best_params["classifier__n_neighbors"] in {3, 5}
    assert result.cv_score is not None
    assert 0.0 <= result.cv_score <= 1.0
    assert result.training_time_seconds >= 0.0
    assert result.pipeline.predict(x_test).shape == (len(x_test),)


def test_train_all_models_without_tuning(split_data) -> None:
    x_train, x_test, y_train, _ = split_data
    settings = config.ExperimentSettings(
        random_seed=42, cv_folds=3, tune_hyperparameters=False, fast_mode=True, n_jobs=1
    )
    results, failures = model_training.train_all_models(x_train, y_train, settings=settings)

    assert failures == []
    assert set(results) == set(config.MODEL_NAMES)
    for name, result in results.items():
        assert result.cv_score is None, name
        assert result.pipeline.predict(x_test).shape == (len(x_test),)


def test_training_is_reproducible(split_data) -> None:
    x_train, x_test, y_train, _ = split_data
    settings = config.ExperimentSettings(
        random_seed=42, cv_folds=3, tune_hyperparameters=False, fast_mode=True, n_jobs=1
    )
    first, _ = model_training.train_all_models(x_train, y_train, settings=settings)
    second, _ = model_training.train_all_models(x_train, y_train, settings=settings)

    for name in ("Decision Tree", "Random Forest", "K-Nearest Neighbors", "Naive Bayes"):
        assert np.array_equal(
            first[name].pipeline.predict(x_test),
            second[name].pipeline.predict(x_test),
        ), name

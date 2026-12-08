"""The six traditional classifiers and their hyper-parameter search.

Every model is a full scikit-learn ``Pipeline``: preprocessing + classifier.
That means one object can be fitted, evaluated and later reused by the
Streamlit prediction page without any risk of applying a different
transformation than the one used in training.

Design notes
------------
* The same training rows are used for all six models.
* Numeric features are scaled for Logistic Regression, KNN and SVM, where the
  scale of a feature changes the result.  Trees and Naive Bayes use the same
  pipeline without scaling, because scaling has no effect on them.
* Class weights are set to ``"balanced"`` where the algorithm supports it, so
  rare diseases are not ignored.
* No deep learning and no neural networks are used anywhere.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from src import preprocessing

__all__ = [
    "ModelSpec",
    "ModelTrainingResult",
    "get_model_specs",
    "tune_and_fit_model",
    "train_all_models",
]


@dataclass
class ModelSpec:
    """A model definition: its pipeline, search space and scaling choice."""

    name: str
    pipeline: Pipeline
    param_grid: dict[str, list] = field(default_factory=dict)
    scale_numeric: bool = True
    supports_probability: bool = True
    note: str = ""


@dataclass
class ModelTrainingResult:
    """What happened while tuning and fitting one model."""

    name: str
    pipeline: Pipeline
    best_params: dict
    cv_score: float | None
    cv_scoring: str
    tuning_time_seconds: float
    training_time_seconds: float
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------


def get_model_specs(
    random_seed: int | None = None,
    param_grids: dict[str, dict[str, list]] | None = None,
) -> dict[str, ModelSpec]:
    """Return the six model specifications keyed by display name.

    Parameters
    ----------
    random_seed:
        Seed forwarded to every estimator that accepts one.
    param_grids:
        Optional replacement search spaces, e.g. ``config.FAST_PARAM_GRIDS``.
    """
    seed = config.RANDOM_SEED if random_seed is None else random_seed
    grids = config.MODEL_PARAM_GRIDS if param_grids is None else param_grids

    definitions = {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=seed,
            ),
            True,
            "Linear model; needs scaled inputs to converge quickly.",
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=seed),
            False,
            "Tree splits are unaffected by feature scaling.",
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=seed,
                n_jobs=config.N_JOBS,
            ),
            False,
            "Averages many trees; scaling is irrelevant, seeds are fixed.",
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            True,
            "Distance based, so features must be on the same scale.",
        ),
        "Support Vector Machine": (
            SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=seed,
            ),
            True,
            "RBF kernel needs scaled features; probability=True enables "
            "predict_proba through internal calibration.",
        ),
        "Naive Bayes": (
            GaussianNB(),
            True,
            "Gaussian assumption on continuous inputs; very fast baseline.",
        ),
    }

    specs: dict[str, ModelSpec] = {}
    for name, (estimator, scale_numeric, note) in definitions.items():
        specs[name] = ModelSpec(
            name=name,
            pipeline=preprocessing.build_pipeline(estimator, scale_numeric=scale_numeric),
            param_grid=dict(grids.get(name, {})),
            scale_numeric=scale_numeric,
            supports_probability=hasattr(estimator, "predict_proba"),
            note=note,
        )
    return specs


# ---------------------------------------------------------------------------
# Tuning and fitting
# ---------------------------------------------------------------------------


def tune_and_fit_model(
    spec: ModelSpec,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splitter: object | None,
    scoring: str | None = None,
    n_jobs: int | None = None,
    tune: bool = True,
) -> ModelTrainingResult:
    """Tune one model on the training data, then refit it on all of it.

    ``GridSearchCV(..., refit=True)`` does both steps in one call: the search
    runs on the training split only and the winning configuration is refitted
    on the complete training split.  The test set is never involved, so
    hyper-parameters cannot be chosen using test performance.
    """
    scoring_name = config.CV_SCORING if scoring is None else scoring
    jobs = config.N_JOBS if n_jobs is None else n_jobs
    notes: list[str] = []
    best_params: dict = {}
    cv_score: float | None = None
    tuning_seconds = 0.0

    use_search = bool(tune and spec.param_grid and cv_splitter is not None)
    if tune and cv_splitter is None:
        notes.append("Cross-validation was unavailable, so default hyper-parameters were used.")
    elif tune and not spec.param_grid:
        notes.append("No search space was configured; default hyper-parameters were used.")

    if use_search:
        search = GridSearchCV(
            estimator=spec.pipeline,
            param_grid=spec.param_grid,
            scoring=scoring_name,
            cv=cv_splitter,
            n_jobs=jobs,
            refit=True,
            return_train_score=False,
        )
        started = time.perf_counter()
        search.fit(x_train, y_train)
        tuning_seconds = time.perf_counter() - started
        pipeline = search.best_estimator_
        best_params = {
            key: (value if not isinstance(value, np.generic) else value.item())
            for key, value in search.best_params_.items()
        }
        cv_score = float(search.best_score_)
        notes.append(
            f"Best {scoring_name} during {getattr(cv_splitter, 'n_splits', '?')}-fold "
            f"cross-validation: {cv_score:.4f}."
        )
    else:
        started = time.perf_counter()
        spec.pipeline.fit(x_train, y_train)
        tuning_seconds = time.perf_counter() - started
        pipeline = spec.pipeline

    return ModelTrainingResult(
        name=spec.name,
        pipeline=pipeline,
        best_params=best_params,
        cv_score=cv_score,
        cv_scoring=scoring_name,
        tuning_time_seconds=tuning_seconds,
        training_time_seconds=tuning_seconds,
        notes=notes,
    )


def train_all_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    settings: config.ExperimentSettings | None = None,
    param_grids: dict[str, dict[str, list]] | None = None,
    cv_splitter: object | None = None,
    progress_callback: object | None = None,
) -> tuple[dict[str, ModelTrainingResult], list[str]]:
    """Train every configured model and return ``(results, failures)``.

    A model that fails is reported in ``failures`` instead of stopping the
    whole experiment, so one unsupported configuration cannot hide the other
    five results.
    """
    settings = settings or config.ExperimentSettings()
    grids = param_grids
    if grids is None:
        grids = config.FAST_PARAM_GRIDS if settings.fast_mode else config.MODEL_PARAM_GRIDS

    specs = get_model_specs(random_seed=settings.random_seed, param_grids=grids)

    splitter = cv_splitter
    splitter_notes: list[str] = []
    if splitter is None:
        splitter, splitter_notes = preprocessing.make_cv_splitter(
            y_train, folds=settings.cv_folds, random_state=settings.random_seed
        )

    results: dict[str, ModelTrainingResult] = {}
    failures: list[str] = list(splitter_notes)

    for name in config.MODEL_NAMES:
        spec = specs.get(name)
        if spec is None:  # pragma: no cover - defensive
            continue
        if callable(progress_callback):
            progress_callback(name)
        try:
            results[name] = tune_and_fit_model(
                spec,
                x_train,
                y_train,
                cv_splitter=splitter,
                scoring=settings.scoring,
                n_jobs=settings.n_jobs,
                tune=settings.tune_hyperparameters,
            )
        except Exception as exc:  # keep the other models alive
            failures.append(f"{name} could not be trained: {exc}")

    return results, failures

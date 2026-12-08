"""The end-to-end experiment pipeline.

``run_experiment`` loads the real CSV, validates it, splits it, tunes the six
classifiers on the training split only, evaluates each of them once on the
held-out test split and returns a structured :class:`ExperimentResults` object.
Results and fitted pipelines are written to ``results/`` and ``models/`` so the
Streamlit app can reuse them instead of retraining on every click.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import joblib
import numpy as np
import pandas as pd

import config
from src import data_exploration, data_loader, evaluation, model_training, prediction, preprocessing

__all__ = [
    "ExperimentResults",
    "dataset_fingerprint",
    "run_experiment",
    "save_experiment",
    "load_experiment_bundle",
    "load_saved_experiment",
    "results_match",
]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class ExperimentResults:
    """Everything one experiment produced, in memory."""

    metrics: pd.DataFrame
    per_class: pd.DataFrame
    reports: dict[str, dict]
    models: dict[str, object]
    class_labels: list[str]
    dataset_info: dict
    exploration: dict
    settings: dict
    notes: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    fingerprint: dict = field(default_factory=dict)
    created_at: str = ""
    best_model: str | None = None
    best_model_reason: str = ""
    training_profile: dict = field(default_factory=dict)
    split_info: dict = field(default_factory=dict)
    roc_data: dict[str, dict] = field(default_factory=dict)

    @property
    def has_results(self) -> bool:
        """True when at least one model was trained and evaluated."""
        return not self.metrics.empty

    def metrics_for(self, model_name: str) -> dict:
        """Return the stored evaluation dictionary for one model."""
        return self.reports.get(model_name, {})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_jsonable(value: Any) -> Any:
    """Convert numpy/pandas values into JSON-friendly Python objects."""
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, pd.DataFrame):
        return _to_jsonable(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return _to_jsonable(value.to_dict())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, Path):
        return str(value)
    if value is pd.NaT:
        return None
    return value


def dataset_fingerprint(path: str | Path | None = None) -> dict:
    """Identify the dataset file by path, size and modification time.

    The Streamlit app compares this fingerprint before reusing saved models, so
    replacing the CSV can never silently reuse stale models.
    """
    resolved = data_loader.resolve_dataset_path(path)
    try:
        stat = resolved.stat()
    except OSError:
        return {"path": str(resolved), "exists": False, "size_bytes": None, "modified": None}
    return {
        "path": str(resolved),
        "exists": True,
        "size_bytes": int(stat.st_size),
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def results_match(results: ExperimentResults, expected: Mapping[str, Any]) -> bool:
    """Check a saved result against an expected fingerprint and settings."""
    if expected.get("fingerprint") is not None:
        if results.fingerprint.get("size_bytes") != expected["fingerprint"].get("size_bytes"):
            return False
        if results.fingerprint.get("modified") != expected["fingerprint"].get("modified"):
            return False
    if expected.get("settings") is not None:
        if results.settings != expected["settings"]:
            return False
    return True


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


def run_experiment(
    dataset_path: str | Path | None = None,
    settings: config.ExperimentSettings | None = None,
    param_grids: dict[str, dict[str, list]] | None = None,
    save: bool = True,
    reuse_saved: bool = False,
    results_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> ExperimentResults:
    """Run the full experiment and return the results.

    Parameters
    ----------
    dataset_path:
        CSV location; defaults to ``config.DATASET_PATH``.
    settings:
        Reproducibility settings (seed, split, folds, tuning mode).
    param_grids:
        Optional replacement search spaces.
    save:
        Write results JSON/CSV and the fitted pipelines to disk.
    reuse_saved:
        When a saved bundle exists for the same dataset fingerprint and the
        same settings, return it instead of retraining.
    """
    active_settings = settings or config.ExperimentSettings()
    results_path = Path(results_dir) if results_dir is not None else config.RESULTS_DIR
    models_path = Path(models_dir) if models_dir is not None else config.MODELS_DIR

    resolved = data_loader.resolve_dataset_path(dataset_path)
    fingerprint = dataset_fingerprint(resolved)

    if reuse_saved:
        saved, reason = load_saved_experiment(
            models_dir=models_path,
            expected={"fingerprint": fingerprint, "settings": active_settings.to_dict()},
        )
        if saved is not None:
            saved.notes.append("Loaded the saved experiment instead of retraining: " + reason)
            return saved

    frame = data_loader.load_dataset(resolved)
    notes: list[str] = []
    failures: list[str] = []

    # --- Step 1: validate and explore -------------------------------------
    exploration = data_exploration.explore_dataset(frame)
    dataset_info = data_loader.dataset_summary(frame)

    # --- Step 2: build X and y -------------------------------------------
    features_raw, target_raw = data_loader.get_feature_target(frame)
    features = preprocessing.clean_feature_frame(features_raw)

    missing_target = int(target_raw.isna().sum())
    if missing_target:
        notes.append(
            f"{missing_target} records have no {config.TARGET_COLUMN} value and were "
            "removed: a supervised model cannot learn from an unlabelled row."
        )
        keep = target_raw.notna()
        features = features.loc[keep].reset_index(drop=True)
        target_raw = target_raw.loc[keep].reset_index(drop=True)

    target = target_raw.astype(str)

    # --- Step 3: split ----------------------------------------------------
    x_train, x_test, y_train, y_test, split_notes = preprocessing.split_train_test(
        features,
        target,
        test_size=active_settings.test_size,
        random_state=active_settings.random_seed,
    )
    notes.extend(split_notes)

    split_info = {
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "test_size": float(active_settings.test_size),
        "random_state": int(active_settings.random_seed),
        "n_classes_total": int(target.nunique()),
        "n_classes_in_train": int(y_train.nunique()),
        "n_classes_in_test": int(y_test.nunique()),
        "classes_only_in_train": sorted(set(y_train.unique()) - set(y_test.unique())),
        "classes_only_in_test": sorted(set(y_test.unique()) - set(y_train.unique())),
    }
    if split_info["classes_only_in_test"]:
        notes.append(
            "Some disease classes appear only in the test split "
            f"({', '.join(split_info['classes_only_in_test'])}), so their recall cannot "
            "be measured from the training data."
        )

    # --- Step 4: tune and fit on the training split only ------------------
    cv_splitter, cv_notes = preprocessing.make_cv_splitter(
        y_train, folds=active_settings.cv_folds, random_state=active_settings.random_seed
    )
    notes.extend(cv_notes)

    trained, train_failures = model_training.train_all_models(
        x_train,
        y_train,
        settings=active_settings,
        param_grids=param_grids,
        cv_splitter=cv_splitter,
        progress_callback=progress_callback,
    )
    failures.extend(train_failures)

    # --- Step 5: evaluate once on the held-out test split -----------------
    reports: dict[str, dict] = {}
    roc_data: dict[str, dict] = {}
    models: dict[str, object] = {}
    per_class_tables: list[pd.DataFrame] = []

    for name, training_result in trained.items():
        model = training_result.pipeline
        models[name] = model
        try:
            report = evaluation.evaluate_classifier(
                model,
                x_test,
                y_test,
                training_time_seconds=training_result.training_time_seconds,
                model_name=name,
            )
            report["best_params"] = training_result.best_params
            report["cv_score"] = training_result.cv_score
            report["training_notes"] = training_result.notes
            reports[name] = report

            curves = evaluation.roc_curve_data(model, x_test, y_test)
            if curves:
                roc_data[name] = curves

            table = evaluation.per_class_metrics(model, x_test, y_test, name)
            if not table.empty:
                per_class_tables.append(table)
        except Exception as exc:  # keep the remaining models
            failures.append(f"{name} could not be evaluated: {exc}")

    metrics = evaluation.build_metrics_table(reports)
    if not metrics.empty:
        metrics["cv_f1_macro"] = [
            reports.get(name, {}).get("cv_score") for name in metrics["model"]
        ]

    per_class = (
        pd.concat(per_class_tables, ignore_index=True) if per_class_tables else pd.DataFrame()
    )

    best_model, best_reason = evaluation.select_best_model(metrics)

    training_profile = prediction.build_training_profile(x_train)

    results = ExperimentResults(
        metrics=metrics,
        per_class=per_class,
        reports=reports,
        models=models,
        class_labels=sorted(target.unique().tolist()),
        dataset_info=dataset_info,
        exploration=exploration,
        settings=active_settings.to_dict(),
        notes=notes,
        failures=failures,
        fingerprint=fingerprint,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        best_model=best_model,
        best_model_reason=best_reason,
        training_profile=training_profile,
        split_info=split_info,
        roc_data=roc_data,
    )

    if save:
        save_experiment(results, results_dir=results_path, models_dir=models_path)

    return results


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_experiment(
    results: ExperimentResults,
    results_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> dict:
    """Write results as JSON/CSV plus a joblib bundle with the fitted models."""
    results_path = Path(results_dir) if results_dir is not None else config.RESULTS_DIR
    models_path = Path(models_dir) if models_dir is not None else config.MODELS_DIR
    results_path.mkdir(parents=True, exist_ok=True)
    models_path.mkdir(parents=True, exist_ok=True)

    payload = {
        "created_at": results.created_at,
        "fingerprint": results.fingerprint,
        "settings": results.settings,
        "dataset_info": results.dataset_info,
        "split_info": results.split_info,
        "class_labels": results.class_labels,
        "best_model": results.best_model,
        "best_model_reason": results.best_model_reason,
        "notes": results.notes,
        "failures": results.failures,
        "metrics": results.metrics.to_dict(orient="records"),
        "per_class": results.per_class.to_dict(orient="records")
        if not results.per_class.empty
        else [],
        "reports": {name: report for name, report in results.reports.items()},
        "roc_available": sorted(results.roc_data.keys()),
    }

    json_path = results_path / config.EXPERIMENT_RESULTS_PATH.name
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(_to_jsonable(payload), handle, indent=2, ensure_ascii=False)

    settings_path = results_path / config.SETTINGS_SNAPSHOT_PATH.name
    with settings_path.open("w", encoding="utf-8") as handle:
        json.dump(
            _to_jsonable(
                {
                    "settings": results.settings,
                    "dataset_fingerprint": results.fingerprint,
                    "created_at": results.created_at,
                }
            ),
            handle,
            indent=2,
            ensure_ascii=False,
        )

    metrics_path = results_path / config.METRICS_TABLE_PATH.name
    results.metrics.to_csv(metrics_path, index=False)

    per_class_path = results_path / config.PER_CLASS_METRICS_PATH.name
    if not results.per_class.empty:
        results.per_class.to_csv(per_class_path, index=False)

    bundle_path = models_path / config.MODEL_BUNDLE_PATH.name
    joblib.dump(
        {
            "models": results.models,
            "metrics": results.metrics,
            "per_class": results.per_class,
            "reports": results.reports,
            "class_labels": results.class_labels,
            "dataset_info": results.dataset_info,
            "settings": results.settings,
            "notes": results.notes,
            "failures": results.failures,
            "fingerprint": results.fingerprint,
            "created_at": results.created_at,
            "best_model": results.best_model,
            "best_model_reason": results.best_model_reason,
            "training_profile": results.training_profile,
            "split_info": results.split_info,
            "roc_data": results.roc_data,
        },
        bundle_path,
    )

    return {
        "results_json": str(json_path),
        "metrics_csv": str(metrics_path),
        "per_class_csv": str(per_class_path) if not results.per_class.empty else None,
        "settings_json": str(settings_path),
        "model_bundle": str(bundle_path),
    }


def load_experiment_bundle(bundle_path: str | Path | None = None) -> dict | None:
    """Read the saved joblib bundle, or ``None`` when it does not exist."""
    path = Path(bundle_path) if bundle_path is not None else config.MODEL_BUNDLE_PATH
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError(
            f"The saved model bundle could not be read:\n    {path}\n"
            f"Details: {exc}\n"
            "Delete the file and run the experiment again to rebuild it."
        ) from exc


def load_saved_experiment(
    models_dir: str | Path | None = None,
    expected: Mapping[str, Any] | None = None,
) -> tuple[ExperimentResults | None, str]:
    """Load the saved experiment, optionally checking it still applies.

    Returns ``(results, reason)``.  ``results`` is ``None`` when nothing has
    been saved yet or when the saved run belongs to a different dataset file
    or different settings, and ``reason`` explains which case occurred.
    """
    models_path = Path(models_dir) if models_dir is not None else config.MODELS_DIR
    bundle_path = models_path / config.MODEL_BUNDLE_PATH.name

    if not bundle_path.exists():
        return None, (
            "No trained models have been saved yet. Run the experiment from the "
            "Streamlit sidebar to create them."
        )

    try:
        bundle = load_experiment_bundle(bundle_path)
    except RuntimeError as exc:
        return None, str(exc)

    if not bundle:
        return None, "The saved model bundle is empty."

    results = ExperimentResults(
        metrics=bundle.get("metrics", pd.DataFrame()),
        per_class=bundle.get("per_class", pd.DataFrame()),
        reports=bundle.get("reports", {}),
        models=bundle.get("models", {}),
        class_labels=bundle.get("class_labels", []),
        dataset_info=bundle.get("dataset_info", {}),
        exploration=bundle.get("exploration", {}),
        settings=bundle.get("settings", {}),
        notes=list(bundle.get("notes", [])),
        failures=list(bundle.get("failures", [])),
        fingerprint=bundle.get("fingerprint", {}),
        created_at=bundle.get("created_at", ""),
        best_model=bundle.get("best_model"),
        best_model_reason=bundle.get("best_model_reason", ""),
        training_profile=bundle.get("training_profile", {}),
        split_info=bundle.get("split_info", {}),
        roc_data=bundle.get("roc_data", {}),
    )

    if expected:
        if expected.get("settings") is not None and results.settings != expected["settings"]:
            return None, (
                "Saved models were trained with different settings. "
                "Run the experiment again to apply the current settings."
            )
        expected_fingerprint = expected.get("fingerprint")
        if expected_fingerprint:
            if results.fingerprint.get("size_bytes") != expected_fingerprint.get("size_bytes") or (
                results.fingerprint.get("modified") != expected_fingerprint.get("modified")
            ):
                return None, (
                    "Saved models were trained on a different version of the dataset file. "
                    "Run the experiment again to refresh them."
                )

    return results, f"saved run from {results.created_at or 'an earlier session'}"

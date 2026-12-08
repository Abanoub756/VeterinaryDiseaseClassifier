"""Streamlit application for the VeterinaryDiseaseClassifier project.

Run it from the project folder with::

    streamlit run app.py

The app never invents numbers.  Every statistic, chart and metric is computed
from the CSV configured in ``config.py`` and from models trained by
``src.experiments``.  When the dataset or the trained models are missing, the
page explains what to do instead of showing placeholder results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src import (  # noqa: E402
    data_exploration,
    data_loader,
    evaluation,
    experiments,
    prediction,
    preprocessing,
    visualizations,
)

st.set_page_config(
    page_title="Veterinary Disease Classifier",
    page_icon="🐾",
    layout="wide",
)

ALGORITHM_SUMMARIES = {
    "Logistic Regression": (
        "A linear model that estimates one weight per feature and per disease class, "
        "then turns the weighted sum into a probability with the softmax function. "
        "It is fast, stable and easy to interpret, but it can only draw straight "
        "decision boundaries, so complex interactions between symptoms are missed."
    ),
    "Decision Tree": (
        "Splits the data with a sequence of yes/no questions (for example "
        "'Body_Temperature > 39.4'). Each split is chosen to make the child groups "
        "purer. Very readable, but a deep tree memorises noise, so its depth and "
        "minimum leaf size must be limited."
    ),
    "Random Forest": (
        "Builds many decision trees on bootstrap samples with random feature subsets "
        "and averages their votes. The averaging reduces the variance of a single "
        "tree and usually gives strong accuracy with little tuning, at the cost of "
        "being slower and harder to read."
    ),
    "K-Nearest Neighbors": (
        "Stores the training rows and classifies a new case by the majority vote of "
        "its k nearest neighbours in feature space. It learns nothing during "
        "training, but it needs scaled features, becomes slow with large datasets, "
        "and suffers in high dimensions where distances lose meaning."
    ),
    "Support Vector Machine": (
        "Looks for the boundary that leaves the widest margin between classes, using "
        "the kernel trick to bend that boundary when the classes are not linearly "
        "separable. Strong on medium-sized tabular data, but sensitive to the C and "
        "gamma settings and slower to train."
    ),
    "Naive Bayes": (
        "Applies Bayes' theorem and assumes features are independent given the class. "
        "That assumption is rarely true for symptoms, yet the model is extremely fast "
        "and works as a baseline that shows how much the other models actually add."
    ),
}


# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_dataset_cached(path_str: str, size_bytes: int, modified: str) -> pd.DataFrame:
    """Load the CSV once per file version."""
    return data_loader.load_dataset(Path(path_str))


@st.cache_resource(show_spinner="Training and evaluating the six models. This can take a few minutes...")
def train_cached(
    path_str: str,
    size_bytes: int,
    modified: str,
    settings_key: str,
    nonce: int,
) -> experiments.ExperimentResults:
    """Run the full experiment once per dataset version and settings."""
    settings = config.ExperimentSettings(**json.loads(settings_key))
    return experiments.run_experiment(Path(path_str), settings=settings, save=True)


@st.cache_resource(show_spinner=False)
def saved_experiment_cached(
    models_dir: str,
    size_bytes: int,
    modified: str,
    settings_key: str,
) -> tuple[experiments.ExperimentResults | None, str]:
    """Load the previously saved experiment when it still matches."""
    settings = config.ExperimentSettings(**json.loads(settings_key))
    expected = {
        "settings": settings.to_dict(),
        "fingerprint": {"size_bytes": size_bytes, "modified": modified},
    }
    return experiments.load_saved_experiment(models_dir=Path(models_dir), expected=expected)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def sidebar_controls() -> dict:
    """Render the sidebar and return the current control values."""
    st.sidebar.title("🐾 Controls")

    st.sidebar.subheader("Dataset")
    path_text = st.sidebar.text_input(
        "Path to the CSV file",
        value=str(config.DATASET_PATH),
        help=(
            "Full path of cleaned_animal_disease_prediction.csv. The default comes from "
            "config.py (DATASET_PATH). Windows paths with spaces are fine."
        ),
    )

    st.sidebar.subheader("Experiment settings")
    seed = st.sidebar.number_input(
        "Random seed", min_value=0, max_value=100000, value=config.RANDOM_SEED, step=1
    )
    test_size = st.sidebar.slider(
        "Test set share", min_value=0.10, max_value=0.40, value=config.TEST_SIZE, step=0.05
    )
    cv_folds = st.sidebar.number_input(
        "Cross-validation folds", min_value=2, max_value=10, value=config.CV_FOLDS, step=1
    )
    fast_mode = st.sidebar.checkbox(
        "Quick tuning (smaller search grids)",
        value=False,
        help="Uses one candidate configuration per model. Faster, but no real search.",
    )

    st.sidebar.caption(
        "Models are trained only when you press the button below. Results are saved in "
        "models/ and results/ and reused on the next visit."
    )
    retrain = st.sidebar.button("Train / retrain the six models", type="primary")

    return {
        "path_text": path_text.strip(),
        "seed": int(seed),
        "test_size": float(test_size),
        "cv_folds": int(cv_folds),
        "fast_mode": bool(fast_mode),
        "retrain": retrain,
    }


def resolve_experiment(
    dataset: pd.DataFrame | None,
    fingerprint: dict,
    settings: config.ExperimentSettings,
    retrain: bool,
) -> tuple[experiments.ExperimentResults | None, str]:
    """Return the experiment results to display, training only when asked."""
    if dataset is None or not fingerprint.get("exists"):
        return None, "The dataset is not available, so no model can be trained."

    settings_key = settings.key()
    cache_key = (
        fingerprint.get("path"),
        fingerprint.get("size_bytes"),
        fingerprint.get("modified"),
        settings_key,
    )

    if retrain:
        nonce = int(st.session_state.get("run_nonce", 0)) + 1
        st.session_state["run_nonce"] = nonce
        results = train_cached(
            str(fingerprint["path"]),
            int(fingerprint["size_bytes"]),
            str(fingerprint["modified"]),
            settings_key,
            nonce,
        )
        st.session_state["experiment"] = results
        st.session_state["experiment_key"] = cache_key
        return results, f"trained just now ({results.created_at})"

    stored = st.session_state.get("experiment")
    if stored is not None and st.session_state.get("experiment_key") == cache_key:
        return stored, f"trained earlier in this session ({stored.created_at})"

    saved, reason = saved_experiment_cached(
        str(config.MODELS_DIR),
        int(fingerprint.get("size_bytes") or 0),
        str(fingerprint.get("modified") or ""),
        settings_key,
    )
    if saved is not None:
        st.session_state["experiment"] = saved
        st.session_state["experiment_key"] = cache_key
        return saved, reason
    return None, reason


# ---------------------------------------------------------------------------
# Section A: overview
# ---------------------------------------------------------------------------


def section_overview(dataset: pd.DataFrame | None, dataset_error: str | None,
                     results: experiments.ExperimentResults | None, results_source: str) -> None:
    st.title("Veterinary Disease Classifier")
    st.caption(
        "Comparing six traditional machine-learning algorithms for predicting an "
        "animal disease from species, symptoms and health measurements."
    )

    st.markdown(
        """
**The problem.** Given an animal's species, breed, age, gender, weight, up to four
recorded symptoms, symptom duration, body temperature and heart rate, predict which
disease label the record belongs to. This is a supervised **multi-class
classification** task: the target is `Disease_Prediction`, and it is never used as an
input feature.

**Dataset.** The *Animal Disease Prediction* dataset, loaded at run time from the CSV
path configured in `config.py`. Its species, disease classes, record count and class
balance are all computed from the file itself, so the numbers below always describe
the data that is actually loaded.
"""
    )

    if dataset_error:
        st.error(dataset_error)
    elif dataset is not None:
        summary = data_loader.dataset_summary(dataset)
        columns = st.columns(4)
        columns[0].metric("Records", f"{summary['n_records']:,}")
        columns[1].metric("Columns", summary["n_columns"])
        columns[2].metric("Input features", summary["n_feature_columns"])
        columns[3].metric("Disease classes", summary["n_disease_classes"])

        columns = st.columns(3)
        columns[0].metric("Animal types", len(summary["animal_types"]))
        columns[1].metric("Missing cells", f"{summary['n_missing_cells']:,}")
        columns[2].metric("Duplicate rows", f"{summary['n_duplicate_rows']:,}")

        st.write("**Animal types in the dataset:** " + ", ".join(summary["animal_types"]))

        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                visualizations.animal_type_distribution_chart(dataset),
                use_container_width=True,
             key="chart_1")
        with right:
            st.plotly_chart(
                visualizations.disease_distribution_chart(dataset),
                use_container_width=True,
             key="chart_2")
    else:
        st.info("No dataset is loaded yet. Set the path in the sidebar.")

    st.subheader("The six algorithms compared")
    st.markdown(
        "\n".join(f"- **{name}**" for name in config.MODEL_NAMES)
        + "\n\nNo deep learning and no neural networks are used; the point is to compare "
        "classic classifiers under identical conditions."
    )

    st.subheader("Experimental methodology")
    st.markdown(
        """
1. **Load and validate** the CSV: column schema, missing values, duplicates, species
   and disease distributions, numeric ranges.
2. **Split** the data once into 80 % training and 20 % test, stratified by disease
   class, with `random_state=42`.
3. **Preprocess inside a scikit-learn pipeline**: median imputation and scaling for
   numeric features, most-frequent imputation and one-hot encoding for categorical
   features. The pipeline is fitted on the training split only.
4. **Tune** each model with cross-validated grid search on the training split, scoring
   by macro F1.
5. **Refit** the winning configuration on the whole training split and evaluate it once
   on the untouched test split.
6. **Record** every metric, timing and artefact so the comparison is reproducible.
"""
    )

    if results is not None and results.has_results:
        st.subheader("Model results available")
        st.caption(f"Results {results_source}.")
        st.dataframe(
            results.metrics.round(4),
            use_container_width=True,
            hide_index=True,
         key="df_1")
        if results.best_model:
            st.success(results.best_model_reason)
    else:
        st.info(
            "No evaluation results yet. Press **Train / retrain the six models** in the "
            "sidebar to run the experiment on your dataset."
        )


# ---------------------------------------------------------------------------
# Section B: dataset explorer
# ---------------------------------------------------------------------------


def section_dataset(dataset: pd.DataFrame | None, dataset_error: str | None) -> None:
    st.header("Dataset explorer")
    if dataset is None:
        st.warning(dataset_error or "No dataset is loaded yet.")
        return

    summary = data_loader.dataset_summary(dataset)
    exploration = data_exploration.explore_dataset(dataset)

    st.subheader("Shape and columns")
    st.write(
        f"{summary['n_records']:,} records x {summary['n_columns']} columns "
        f"({summary['n_feature_columns']} input features + 1 target)."
    )
    st.dataframe(
        pd.DataFrame({"column": list(dataset.columns)}),
        use_container_width=True,
        hide_index=True,
        height=240,
     key="df_2")

    st.subheader("Data preview")
    st.dataframe(dataset.head(20), use_container_width=True, key="df_3")

    st.subheader("Missing values")
    missing = data_loader.missing_value_table(dataset)
    st.dataframe(missing, use_container_width=True, hide_index=True, key="df_4")
    st.plotly_chart(visualizations.missing_values_chart(dataset), use_container_width=True, key="chart_3")

    st.subheader("Duplicates")
    st.write(
        f"Fully duplicated rows: **{summary['n_duplicate_rows']:,}**. "
        "Duplicates are reported but not deleted, because deleting them changes the "
        "class distribution; the effect is discussed in the findings section."
    )

    st.subheader("Numeric features")
    st.dataframe(
        exploration["numeric_summary"].round(3), use_container_width=True, hide_index=True
    , key="df_5")
    st.plotly_chart(visualizations.numeric_overview_chart(dataset), use_container_width=True, key="chart_4")
    column = st.selectbox("Inspect one numeric feature", config.NUMERIC_FEATURES)
    st.plotly_chart(
        visualizations.numeric_distribution_chart(dataset, column), use_container_width=True
    , key="chart_5")

    st.markdown("**Values that could not be parsed as numbers**")
    st.dataframe(
        exploration["invalid_numeric"], use_container_width=True, hide_index=True
    , key="df_6")

    st.markdown("**Values outside the plausible clinical ranges** (reported, not removed)")
    st.dataframe(
        exploration["unusual_values"].round(2), use_container_width=True, hide_index=True
    , key="df_7")

    st.subheader("Categorical features")
    st.dataframe(
        exploration["categorical_summary"], use_container_width=True, hide_index=True
    , key="df_8")

    st.subheader("Animal type and disease class distributions")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            visualizations.animal_type_distribution_chart(dataset), use_container_width=True
        , key="chart_6")
    with right:
        st.plotly_chart(
            visualizations.class_imbalance_chart(exploration["class_imbalance"]["counts"]),
            use_container_width=True,
         key="chart_7")

    st.subheader("Correlation between numeric features")
    st.plotly_chart(visualizations.correlation_heatmap(dataset), use_container_width=True, key="chart_8")

    st.subheader("Animal type against disease class")
    st.plotly_chart(
        visualizations.animal_disease_heatmap(exploration["animal_disease_crosstab"]),
        use_container_width=True,
     key="chart_9")

    st.subheader("Data-quality observations")
    imbalance = exploration["class_imbalance"]
    leakage = exploration["leakage"]
    overlap = exploration["symptom_overlap"]

    st.markdown(
        f"""
- **Imbalance ratio** (largest class / smallest class): {imbalance['imbalance_ratio']}.
- Classes with fewer than 5 records: {imbalance['n_classes_below_5_records']}.
- Diseases that appear under a single animal type: {leakage['n_diseases_seen_in_one_animal_type']}.
- Feature rows carrying conflicting labels: {leakage['n_feature_combinations_with_conflicting_labels']}.
- Rows repeating the same symptom value in several symptom columns: {overlap['rows_with_repeated_value']}.
- Rows with no symptom recorded at all: {overlap['rows_with_no_symptom']}.
"""
    )
    with st.expander("Pairwise agreement between symptom columns"):
        st.json(overlap["pairwise_agreement"] or {})
    with st.expander("Why these checks matter"):
        st.write(leakage["note"])


# ---------------------------------------------------------------------------
# Section C: model comparison
# ---------------------------------------------------------------------------


def section_models(results: experiments.ExperimentResults | None, results_source: str) -> None:
    st.header("Model comparison")
    if results is None or not results.has_results:
        st.info(
            "No trained models yet. Press **Train / retrain the six models** in the "
            "sidebar, and the comparison of all six algorithms will appear here."
        )
        return

    st.caption(f"Results {results_source}. All models share the same split and preprocessing.")

    metrics = results.metrics
    st.subheader("Metrics table")
    formatted = metrics.style.format(
        {
            "accuracy": "{:.4f}",
            "precision_macro": "{:.4f}",
            "recall_macro": "{:.4f}",
            "f1_macro": "{:.4f}",
            "f1_weighted": "{:.4f}",
            "balanced_accuracy": "{:.4f}",
            "roc_auc_ovr_macro": "{:.4f}",
            "cv_f1_macro": "{:.4f}",
            "training_time_seconds": "{:.2f}",
            "inference_time_ms_per_sample": "{:.3f}",
        },
        na_rep="n/a",
    )
    st.dataframe(formatted, use_container_width=True, hide_index=True, key="df_9")

    st.subheader("Metric by metric")
    metric_columns = [
        ("accuracy", "Accuracy"),
        ("precision_macro", "Precision (macro)"),
        ("recall_macro", "Recall (macro)"),
        ("f1_macro", "F1 (macro)"),
        ("f1_weighted", "F1 (weighted)"),
        ("balanced_accuracy", "Balanced accuracy"),
    ]
    for start in range(0, len(metric_columns), 2):
        columns = st.columns(2)
        for column, (metric, label) in zip(columns, metric_columns[start:start + 2]):
            with column:
                st.plotly_chart(
                    visualizations.model_metric_chart(metrics, metric, title=label),
                    use_container_width=True,
                 key=f"chart_metric_{metric}")

    st.subheader("Confusion matrix and classification report")
    model_names = list(results.reports.keys())
    selected = st.selectbox("Model", model_names, key="comparison_model")
    report = results.reports[selected]

    left, right = st.columns([1.2, 1])
    with left:
        st.plotly_chart(
            visualizations.confusion_matrix_chart(
                report["confusion_matrix"],
                report["labels"],
                title=f"Confusion matrix - {selected}",
            ),
            use_container_width=True,
         key="chart_11")
    with right:
        st.markdown("**Classification report**")
        table = evaluation.classification_report_frame(report["classification_report"])
        st.dataframe(table.round(4), use_container_width=True, hide_index=True, key="df_10")
        if report.get("best_params"):
            st.markdown("**Selected hyper-parameters**")
            st.json(report["best_params"])
        if report.get("roc_auc_reason"):
            st.caption(f"ROC-AUC: {report['roc_auc_reason']}")

    st.subheader("Per-class performance for every model")
    if results.per_class.empty:
        st.info("Per-class metrics are not available.")
    else:
        st.dataframe(
            results.per_class.round(4).sort_values(["disease_class", "model"]),
            use_container_width=True,
            hide_index=True,
         key="df_11")

    st.subheader("Training and inference time")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            visualizations.timing_chart(
                metrics, "training_time_seconds", "Training time (tuning + refit)"
            ),
            use_container_width=True,
         key="chart_12")
    with right:
        st.plotly_chart(
            visualizations.timing_chart(
                metrics, "inference_time_ms_per_sample", "Inference time per sample (ms)"
            ),
            use_container_width=True,
         key="chart_13")

    st.subheader("ROC curves (one-vs-rest)")
    roc_models = sorted(results.roc_data.keys())
    if not roc_models:
        st.info(
            "ROC curves are unavailable: no model produced usable multi-class "
            "probability scores for this split."
        )
    else:
        roc_model = st.selectbox("Model for ROC curves", roc_models, key="roc_model")
        st.plotly_chart(
            visualizations.roc_curves_chart(
                results.roc_data[roc_model], f"ROC curves - {roc_model}"
            ),
            use_container_width=True,
         key="chart_14")

    st.subheader("Which model is best here?")
    if results.best_model:
        st.success(results.best_model_reason)
    st.markdown(
        """
Read the ranking as *on this dataset, with this split and these settings*. Macro F1
is the selection metric because it weights every disease class equally, so a model
cannot win by only handling the most common disease. Accuracy alone would hide that.
No algorithm is universally better: on another dataset, or with different features,
the order can change completely.
"""
    )

    if results.failures:
        st.warning("Some steps reported problems:\n\n" + "\n".join(f"- {f}" for f in results.failures))
    if results.notes:
        with st.expander("Methodological notes recorded during the run"):
            st.write("\n".join(f"- {note}" for note in results.notes))


# ---------------------------------------------------------------------------
# Section D: prediction playground
# ---------------------------------------------------------------------------


def _options_with_missing(profile: dict, column: str, missing_label: str) -> list[str]:
    values = profile.get("categorical", {}).get(column, [])
    return [missing_label] + list(values)


def section_prediction(results: experiments.ExperimentResults | None) -> None:
    st.header("Interactive disease prediction")
    if results is None or not results.models:
        st.info(
            "The playground needs trained models. Press **Train / retrain the six "
            "models** in the sidebar first; predictions always come from the models "
            "produced by the experiment, never from a hardcoded rule."
        )
        return

    profile = results.training_profile or {}
    numeric_profile = profile.get("numeric", {})

    def numeric_default(column: str) -> float:
        info = numeric_profile.get(column, {})
        value = info.get("median")
        return float(value) if value is not None else 0.0

    with st.form("prediction_form"):
        st.markdown("**Animal information**")
        row1 = st.columns(3)
        with row1[0]:
            animal_options = profile.get("categorical", {}).get("Animal_Type", [])
            animal = st.selectbox("Animal type", animal_options or ["(unknown)"])
        with row1[1]:
            breed = st.text_input(
                "Breed",
                value="",
                help="Type the breed. Values that never appear in the training data are "
                     "ignored by the encoder and a warning is shown.",
            )
        with row1[2]:
            gender_options = profile.get("categorical", {}).get("Gender", [])
            gender = st.selectbox("Gender", gender_options or ["(unknown)"])

        row2 = st.columns(3)
        with row2[0]:
            age = st.number_input(
                "Age (years)", min_value=0.0, max_value=100.0,
                value=numeric_default("Age"), step=0.5,
            )
        with row2[1]:
            weight = st.number_input(
                "Weight (kg)", min_value=0.0, max_value=2000.0,
                value=numeric_default("Weight"), step=0.5,
            )
        with row2[2]:
            heart_rate = st.number_input(
                "Heart rate (beats per minute)", min_value=0.0, max_value=400.0,
                value=numeric_default("Heart_Rate"), step=1.0,
            )

        st.markdown("**Symptoms and measurements**")
        row3 = st.columns(4)
        symptom_values: dict[str, object] = {}
        for index, column in enumerate(["Symptom_1", "Symptom_2", "Symptom_3", "Symptom_4"]):
            with row3[index]:
                choice = st.selectbox(
                    column.replace("_", " "),
                    _options_with_missing(profile, column, "(none)"),
                    key=f"input_{column}",
                )
                symptom_values[column] = np.nan if choice == "(none)" else choice

        row4 = st.columns(4)
        flag_columns = [
            "Appetite_Loss", "Vomiting", "Diarrhea", "Coughing",
        ]
        flag_values: dict[str, object] = {}
        for index, column in enumerate(flag_columns):
            with row4[index]:
                choice = st.selectbox(
                    column.replace("_", " "),
                    _options_with_missing(profile, column, "(not specified)"),
                    key=f"input_{column}",
                )
                flag_values[column] = np.nan if choice == "(not specified)" else choice

        row5 = st.columns(4)
        second_flags = [
            "Labored_Breathing", "Lameness", "Skin_Lesions", "Nasal_Discharge",
        ]
        for index, column in enumerate(second_flags):
            with row5[index]:
                choice = st.selectbox(
                    column.replace("_", " "),
                    _options_with_missing(profile, column, "(not specified)"),
                    key=f"input_{column}",
                )
                flag_values[column] = np.nan if choice == "(not specified)" else choice

        row6 = st.columns(3)
        with row6[0]:
            eye = st.selectbox(
                "Eye discharge",
                _options_with_missing(profile, "Eye_Discharge", "(not specified)"),
                key="input_Eye_Discharge",
            )
            flag_values["Eye_Discharge"] = np.nan if eye == "(not specified)" else eye
        with row6[1]:
            duration_text = st.text_input(
                "Symptom duration", value="3 days",
                help='Free text such as "3 days", "1 week" or "2 weeks"; converted to days.',
            )
        with row6[2]:
            temperature_text = st.text_input(
                "Body temperature", value="39.0",
                help='Degrees Celsius, for example "39.5" or "39.5 C".',
            )

        submitted = st.form_submit_button("Predict disease", type="primary")

    if submitted:
        values: dict[str, object] = {
            "Animal_Type": animal,
            "Breed": breed.strip() or np.nan,
            "Gender": gender,
            "Age": age,
            "Weight": weight,
            "Heart_Rate": heart_rate,
            "Duration": duration_text,
            "Body_Temperature": temperature_text,
            **symptom_values,
            **flag_values,
        }
        input_frame = prediction.build_input_frame(values)
        warnings = prediction.check_value_warnings(input_frame, profile)
        model_predictions = prediction.predict_with_models(results.models, input_frame)

        st.session_state["last_prediction"] = {
            "frame": input_frame,
            "warnings": warnings,
            "predictions": model_predictions,
            "duration_days": float(input_frame["Duration"].iloc[0])
            if not pd.isna(input_frame["Duration"].iloc[0]) else None,
            "temperature": float(input_frame["Body_Temperature"].iloc[0])
            if not pd.isna(input_frame["Body_Temperature"].iloc[0]) else None,
        }

    stored = st.session_state.get("last_prediction")
    if not stored:
        st.caption(
            "Fill the form and press **Predict disease** to see what each trained model "
            "predicts for that case."
        )
        st.info(prediction.DISCLAIMER)
        return

    st.subheader("Model outputs")
    left, right = st.columns(2)
    with left:
        st.markdown("**Parsed values**")
        st.write(
            f"Duration: {stored['duration_days']} days, "
            f"body temperature: {stored['temperature']} C"
        )
        if stored["warnings"]:
            for warning in stored["warnings"]:
                st.warning(warning)
    with right:
        st.markdown("**How often the models agree**")
        labels = [p.predicted_label for p in stored["predictions"] if p.predicted_label]
        if labels:
            counts = pd.Series(labels).value_counts()
            st.write(
                f"{counts.iloc[0]} of {len(labels)} models predicted "
                f"**{counts.index[0]}**."
            )
        else:
            st.write("No model returned a prediction.")

    table = prediction.summarise_predictions(stored["predictions"])
    st.dataframe(table.round({"confidence": 4}), use_container_width=True, hide_index=True, key="df_12")

    st.subheader("Class probabilities per model")
    for item in stored["predictions"]:
        with st.expander(item.model_name):
            if item.error:
                st.error(item.error)
            elif item.probabilities:
                st.plotly_chart(
                    visualizations.probability_chart(
                        item.probabilities, f"Predicted probabilities - {item.model_name}"
                    ),
                    use_container_width=True,
                 key=f"chart_prob_{item.model_name}")
            else:
                st.caption(
                    "This model does not expose class probabilities for this case."
                )

    st.warning(prediction.DISCLAIMER)


# ---------------------------------------------------------------------------
# Section E and F: explanations
# ---------------------------------------------------------------------------


def section_algorithms() -> None:
    st.header("The six algorithms in plain English")
    st.write(
        "Each entry covers the basic idea, how the model works and predicts, the "
        "hyper-parameters that matter here, its advantages and disadvantages, and how "
        "well it suits this veterinary dataset."
    )

    details = {
        "Logistic Regression": {
            "how": (
                "For each class the model computes a weighted sum of the features, "
                "z_k = w_k · x + b_k, and turns the scores into probabilities with the "
                "softmax function p_k = exp(z_k) / sum_j exp(z_j). Training minimises the "
                "cross-entropy between predicted and true classes, usually with an L2 "
                "penalty that keeps the weights small."
            ),
            "predict": "The class with the highest probability wins.",
            "params": "`C` (inverse regularisation strength), `class_weight`, `max_iter`.",
            "pros": "Fast, stable, gives calibrated probabilities, coefficients can be read as effects.",
            "cons": "Only linear boundaries; interactions between symptoms must be engineered by hand.",
            "fit": (
                "A strong, honest baseline. With one-hot symptoms the feature space is wide, "
                "so regularisation matters, and it may underfit if diseases depend on "
                "combinations of symptoms."
            ),
        },
        "Decision Tree": {
            "how": (
                "The tree recursively splits the data on the feature and threshold that most "
                "reduce impurity (Gini or entropy). Each leaf then holds the majority class "
                "of the training records that reached it."
            ),
            "predict": "A new case is pushed down the tree by answering each split, and lands in a leaf.",
            "params": "`max_depth`, `min_samples_leaf`, `criterion`, `class_weight`.",
            "pros": "Very interpretable, handles mixed feature types, no scaling needed.",
            "cons": "Unstable (small data changes alter the tree), prone to overfitting, poor probability estimates.",
            "fit": (
                "Useful as an explainable model, but depth must be limited; otherwise it "
                "memorises individual animals instead of learning clinical patterns."
            ),
        },
        "Random Forest": {
            "how": (
                "Builds hundreds of trees, each on a bootstrap sample of the rows and a random "
                "subset of the features at every split, then averages their predicted "
                "probabilities. Averaging many decorrelated trees reduces variance."
            ),
            "predict": "Majority vote (or averaged probability) across all trees.",
            "params": "`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `class_weight`.",
            "pros": "Strong accuracy with little tuning, robust to outliers and irrelevant features, gives feature importances.",
            "cons": "Slower and larger, harder to explain, importances can be biased toward high-cardinality features.",
            "fit": (
                "Usually the best all-round choice for tabular clinical data like this, and "
                "its impurity-based importances give a first look at which features matter."
            ),
        },
        "K-Nearest Neighbors": {
            "how": (
                "Keeps the whole training set. A new case is compared with every stored case "
                "using a distance (Euclidean after scaling), and the k closest neighbours vote, "
                "optionally weighted by 1/distance."
            ),
            "predict": "The majority class among the k nearest training records.",
            "params": "`n_neighbors`, `weights`, `metric`.",
            "pros": "No training phase, naturally non-linear, easy to explain to a non-specialist.",
            "cons": "Needs scaling, slow at prediction time, sensitive to irrelevant features and to k, weak in high dimensions.",
            "fit": (
                "One-hot encoding creates many binary dimensions where distances become less "
                "meaningful, so KNN is expected to trail the tree-based models here; it is "
                "still useful as a non-parametric reference."
            ),
        },
        "Support Vector Machine": {
            "how": (
                "Finds the separating surface that maximises the margin between classes, "
                "allowing some errors through the slack variable controlled by C. The RBF "
                "kernel maps the data into a higher-dimensional space where such a surface "
                "exists."
            ),
            "predict": "The side of the decision surface a case falls on; probabilities come from internal calibration.",
            "params": "`C`, `gamma`, `kernel`, `class_weight`.",
            "pros": "Effective in high-dimensional spaces, memory efficient, strong margins on medium data.",
            "cons": "Slow on large datasets, sensitive to C and gamma, probabilities are calibrated approximations.",
            "fit": (
                "Well suited to a few thousand rows with many one-hot columns, but the tuning "
                "surface is steep and `probability=True` adds internal cross-validation cost."
            ),
        },
        "Naive Bayes": {
            "how": (
                "Applies Bayes' theorem: the posterior of a class is proportional to its prior "
                "times the likelihood of each feature given that class. Gaussian Naive Bayes "
                "models each continuous feature as a normal distribution per class."
            ),
            "predict": "The class with the largest posterior probability.",
            "params": "`var_smoothing` (a small variance floor for numerical stability).",
            "pros": "Extremely fast, works with little data, no tuning needed.",
            "cons": "The independence assumption is violated by correlated symptoms, and the Gaussian assumption is rough for one-hot inputs.",
            "fit": (
                "Best treated as a speed baseline: if the other models barely beat it, the "
                "extra complexity is not buying much."
            ),
        },
    }

    for name in config.MODEL_NAMES:
        info = details[name]
        with st.expander(name, expanded=False):
            st.markdown(ALGORITHM_SUMMARIES[name])
            st.markdown(f"**How it works.** {info['how']}")
            st.markdown(f"**How it predicts.** {info['predict']}")
            st.markdown(f"**Important hyper-parameters.** {info['params']}")
            st.markdown(f"**Advantages.** {info['pros']}")
            st.markdown(f"**Disadvantages.** {info['cons']}")
            st.markdown(f"**Suitability for this dataset.** {info['fit']}")


def section_preprocessing() -> None:
    st.header("How the data is preprocessed")
    st.markdown(
        """
**Missing values.** Numeric gaps are filled with the median of the training split;
categorical gaps with the most frequent value of the training split. Rows are not
dropped silently: the only deletions are records whose target label is missing, which
cannot be used for supervised learning, and that count is reported.

**Text to numbers.** `Duration` entries such as `"3 days"`, `"1 week"` and `"2 weeks"`
are converted to days (week = 7, month = 30, year = 365, hour = 1/24). A bare number is
read as days. `Body_Temperature` entries such as `"39.5 C"` are converted to Celsius
(Fahrenheit values are converted, not mixed in). `Age`, `Weight` and `Heart_Rate` are
parsed the same way, so entries like `"12.5 kg"` still work. Anything unreadable
becomes a missing value and is reported, not guessed.

**Categorical encoding.** All categorical columns are one-hot encoded inside the
pipeline with `handle_unknown="ignore"`, so a breed or symptom that never appeared in
training cannot crash a prediction; it is simply ignored and the interface warns you.

**Feature scaling.** `StandardScaler` is applied for Logistic Regression, KNN and SVM,
whose results depend on feature magnitude. Trees and Naive Bayes use the same pipeline
without scaling, because scaling does not change their splits.

**Train/test split.** One stratified 80/20 split with `random_state=42` is created
before any fitting, and the identical split is used for all six models. If a class has
too few records for stratification or for the configured number of folds, the split or
the fold count is reduced and the limitation is reported in the notes.

**Data leakage prevention.** Imputers, encoders and scalers are fitted on the training
split only, inside a `Pipeline`, and then applied unchanged to the test split. Grid
search uses cross-validation inside the training split. The test set is touched once,
after the hyper-parameters are fixed. The target column is removed from the inputs, so
it can never leak.

**Class imbalance.** Class counts are measured, not assumed. Class weights are balanced
where the algorithm supports it, macro F1 and per-class recall are the headline metrics,
and the animal/disease cross-tabulation shows whether a disease is tied to one species,
which would let a model learn the species instead of the clinical pattern.
"""
    )


# ---------------------------------------------------------------------------
# Section G: findings
# ---------------------------------------------------------------------------


def section_findings(
    results: experiments.ExperimentResults | None,
    dataset: pd.DataFrame | None,
) -> None:
    st.header("Final findings")
    if results is None or not results.has_results:
        st.info(
            "Findings are generated from the experiment output, so there is nothing to show "
            "yet. Load the dataset and press **Train / retrain the six models** in the "
            "sidebar; this page will then report the measured results."
        )
        return

    info = results.dataset_info
    split = results.split_info
    metrics = results.metrics

    def fmt_int(value: object) -> str:
        return f"{int(value):,}" if isinstance(value, (int, float)) else "n/a"

    st.subheader("Dataset summary")
    st.markdown(
        f"""
- Records: **{fmt_int(info.get('n_records'))}**, columns: **{info.get('n_columns', 'n/a')}**,
  input features: **{info.get('n_feature_columns', 'n/a')}**.
- Animal types: {', '.join(info.get('animal_types', [])) or 'n/a'}.
- Disease classes: **{info.get('n_disease_classes', 'n/a')}**.
- Duplicate rows: **{fmt_int(info.get('n_duplicate_rows'))}**; missing cells:
  **{fmt_int(info.get('n_missing_cells'))}**.
- Training records: **{fmt_int(split.get('n_train'))}**, test records: **{fmt_int(split.get('n_test'))}**.
"""
    )

    st.subheader("Comparison of the six models")
    ordered = metrics.sort_values("f1_macro", ascending=False)
    st.dataframe(
        ordered[["model", "accuracy", "f1_macro", "f1_weighted", "balanced_accuracy",
                 "training_time_seconds", "inference_time_ms_per_sample"]].round(4),
        use_container_width=True,
        hide_index=True,
     key="df_13")

    if results.best_model:
        best_row = metrics.loc[metrics["model"] == results.best_model].iloc[0]
        st.subheader("Best observed model")
        st.success(results.best_model_reason)
        st.markdown(
            f"""
On the held-out test split, **{results.best_model}** reached accuracy
**{best_row['accuracy']:.4f}**, macro F1 **{best_row['f1_macro']:.4f}**, weighted F1
**{best_row['f1_weighted']:.4f}** and balanced accuracy
**{best_row['balanced_accuracy']:.4f}**. It needed
**{best_row['training_time_seconds']:.2f} s** to tune and fit and about
**{best_row['inference_time_ms_per_sample']:.3f} ms** per prediction.
"""
        )

    fastest_train = metrics.dropna(subset=["training_time_seconds"]).sort_values(
        "training_time_seconds"
    )
    fastest_predict = metrics.dropna(subset=["inference_time_ms_per_sample"]).sort_values(
        "inference_time_ms_per_sample"
    )
    if not fastest_train.empty and not fastest_predict.empty:
        st.subheader("Efficiency")
        st.markdown(
            f"""
- Fastest to train: **{fastest_train.iloc[0]['model']}**
  ({fastest_train.iloc[0]['training_time_seconds']:.2f} s including tuning).
- Fastest to predict: **{fastest_predict.iloc[0]['model']}**
  ({fastest_predict.iloc[0]['inference_time_ms_per_sample']:.3f} ms per sample).
- Slowest to train: **{fastest_train.iloc[-1]['model']}**
  ({fastest_train.iloc[-1]['training_time_seconds']:.2f} s).
"""
        )

    st.subheader("Limitations")
    imbalance = (results.exploration or {}).get("class_imbalance", {})
    limitations = [
        "The dataset is a public, cleaned dataset of unknown clinical provenance. It is not "
        "a validated diagnostic instrument and the models must not be used for real animals.",
        "Records may be duplicated, synthetic or inconsistently labelled; duplicate counts and "
        "conflicting-label counts are reported in the dataset explorer.",
        "Disease classes are imbalanced, so accuracy overstates real performance. Macro F1 and "
        "per-class recall are the metrics to trust.",
        "If a disease occurs under a single animal type, a model can learn the species instead "
        "of the symptoms; the animal/disease heatmap shows whether that shortcut exists.",
        "The single 80/20 split means the numbers carry sampling noise; repeated cross-validation "
        "would give tighter estimates.",
        "Hyper-parameter grids are deliberately small so the experiment runs on a laptop, so the "
        "reported scores are not the ceiling for these algorithms.",
        "The four symptom columns can repeat the same value, which duplicates information and can "
        "inflate the apparent importance of symptoms.",
    ]
    if imbalance.get("imbalance_ratio") is not None:
        limitations.insert(
            3,
            f"The imbalance ratio is {imbalance['imbalance_ratio']:.2f} "
            f"({imbalance['majority_class']} has {imbalance['majority_count']} records, "
            f"{imbalance['minority_class']} has {imbalance['minority_count']}).",
        )
    st.markdown("\n".join(f"- {item}" for item in limitations))

    st.subheader("Conclusion for a presentation")
    if results.best_model:
        best_row = metrics.loc[metrics["model"] == results.best_model].iloc[0]
        st.markdown(
            f"""
Six traditional classifiers were trained on the same stratified split of
{fmt_int(info.get('n_records'))} records describing {info.get('n_disease_classes', 0)} disease
classes. **{results.best_model}** gave the best macro F1
({best_row['f1_macro']:.4f}) with balanced accuracy {best_row['balanced_accuracy']:.4f},
and needed {best_row['training_time_seconds']:.2f} s to tune and fit. The gap between
accuracy ({best_row['accuracy']:.4f}) and balanced accuracy
({best_row['balanced_accuracy']:.4f}) shows how much the class imbalance matters, and
the per-class table shows which diseases are still being missed. The practical
conclusion is that classical machine learning can rank diseases from these features,
but the models are a teaching and screening illustration, not a clinical tool.
"""
        )

    if results.failures:
        st.warning("Problems reported during the run:\n\n" + "\n".join(f"- {f}" for f in results.failures))
    if results.notes:
        with st.expander("All methodological notes from this run"):
            st.write("\n".join(f"- {note}" for note in results.notes))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    controls = sidebar_controls()

    fingerprint = experiments.dataset_fingerprint(controls["path_text"] or config.DATASET_PATH)

    dataset: pd.DataFrame | None = None
    dataset_error: str | None = None
    if not fingerprint.get("exists"):
        dataset_error = data_loader.dataset_help_text(
            controls["path_text"] or config.DATASET_PATH
        )
    else:
        try:
            dataset = load_dataset_cached(
                str(fingerprint["path"]),
                int(fingerprint["size_bytes"]),
                str(fingerprint["modified"]),
            )
        except data_loader.DatasetError as exc:
            dataset_error = str(exc)
        except Exception as exc:  # unexpected but must not kill the page
            dataset_error = (
                f"The dataset could not be loaded:\n\n{exc}\n\n"
                + data_loader.dataset_help_text(controls["path_text"])
            )

    settings = config.ExperimentSettings(
        random_seed=controls["seed"],
        test_size=controls["test_size"],
        cv_folds=controls["cv_folds"],
        fast_mode=controls["fast_mode"],
    )

    results, results_source = resolve_experiment(
        dataset, fingerprint, settings, controls["retrain"]
    )

    tabs = st.tabs(
        [
            "Overview",
            "Dataset explorer",
            "Model comparison",
            "Prediction",
            "Algorithms",
            "Preprocessing",
            "Findings",
        ]
    )
    with tabs[0]:
        section_overview(dataset, dataset_error, results, results_source)
    with tabs[1]:
        section_dataset(dataset, dataset_error)
    with tabs[2]:
        section_models(results, results_source)
    with tabs[3]:
        section_prediction(results)
    with tabs[4]:
        section_algorithms()
    with tabs[5]:
        section_preprocessing()
    with tabs[6]:
        section_findings(results, dataset)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Educational project. Predictions are model outputs, not veterinary diagnoses."
    )


if __name__ == "__main__":
    main()

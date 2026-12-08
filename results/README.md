# results/

Measured output from the experiment pipeline is written here. The folder ships empty:
no metric, chart or conclusion in this project is precomputed, because a result only
means something when it comes from the dataset that was actually loaded.

## Files produced by a run

| File | Contents |
|------|----------|
| `experiment_results.json` | everything in one place: dataset summary, split information, settings, per-model metrics, per-class metrics, confusion matrices, classification reports, notes and failures |
| `model_metrics.csv` | one row per model: accuracy, macro precision/recall, macro and weighted F1, balanced accuracy, ROC-AUC, cross-validation score, training time, inference time |
| `per_class_metrics.csv` | one row per model and disease class: precision, recall, F1, support |
| `experiment_settings.json` | the settings and the dataset fingerprint the run used, so a result can always be traced back to its inputs |

The fitted models themselves are written to `models/trained_models.joblib`.

## How to read them

Start with `model_metrics.csv`, comparing `f1_macro` and `balanced_accuracy` rather than
`accuracy` alone, then open `per_class_metrics.csv` for the classes the models miss. The
Streamlit **Model comparison** and **Findings** tabs present the same numbers with charts
and plain-language interpretation.

## Not in version control

`.gitignore` excludes `results/*.json` and `results/*.csv`; the files are rebuilt by
running the experiment.

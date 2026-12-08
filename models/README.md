# models/

Trained artefacts are written here. The folder ships empty on purpose: a model file is
only meaningful for the exact dataset and settings that produced it.

## What appears here

`trained_models.joblib` – created by `src/experiments.save_experiment` and by the
Streamlit **Train / retrain the six models** button. It contains:

* the six fitted scikit-learn `Pipeline` objects (preprocessing + classifier), which the
  prediction playground uses;
* the metrics table, per-class table and full evaluation reports;
* the dataset fingerprint (path, size, modification time) and the experiment settings;
* the training profile used to warn about out-of-range inputs;
* the class labels and the ROC data.

## Reuse and staleness

The app loads this file instead of retraining, but only when both the dataset
fingerprint and the settings still match. Replace the CSV, change the seed or change the
number of folds, and the saved models are ignored with an explanation until the
experiment is run again.

Delete the file to force a clean retrain.

## Not in version control

`.gitignore` excludes `models/*.joblib`. Regenerate it with the app, or in Python:

```python
from src import experiments
experiments.run_experiment(save=True)
```

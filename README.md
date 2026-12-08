# Veterinary Disease Classifier

A complete, runnable machine-learning project that predicts an animal's disease from
its species, breed, symptoms and health measurements, and compares six traditional
classification algorithms under identical conditions.

The project loads **your local CSV file at run time**. No dataset, no model file and no
experiment result is shipped with the code, because results only mean something when
they come from your data.

---

## 1. Project overview

* **Task:** supervised multi-class classification.
* **Inputs:** animal information, up to four symptoms, symptom duration, body
  temperature, heart rate.
* **Target:** `Disease_Prediction`.
* **Models compared:** Logistic Regression, Decision Tree, Random Forest,
  K-Nearest Neighbors, Support Vector Machine, Gaussian Naive Bayes.
* **Deliverables:** reusable source modules, a six-model experiment pipeline, a
  Streamlit application with seven sections, unit tests, and documentation.

No neural networks and no deep learning are used anywhere.

---

## 2. Research question

> Given a small set of observable animal characteristics and clinical signs, how well
> can traditional machine-learning classifiers predict the recorded disease label, and
> which family of algorithms does best on this dataset when every model is trained on
> the same split with the same preprocessing?

The second half of the question matters: the project reports a *ranking on this
dataset*, not a claim that one algorithm is universally better.

---

## 3. Dataset

**Name:** Animal Disease Prediction dataset (cleaned version).
**Format:** one CSV file, 22 columns, one row per animal record.
**Location:** wherever you keep it on your machine. The path is configured in
`config.py` (see section 11).

Nothing about the dataset is hardcoded. The number of records, the species present, the
disease classes, the class distribution, missing values and duplicates are all computed
from the file when it is loaded.

### 3.1 Columns

| # | Column | Group | Type after cleaning |
|---|--------|-------|---------------------|
| 1 | `Animal_Type` | animal information | categorical |
| 2 | `Breed` | animal information | categorical |
| 3 | `Age` | animal information | numeric |
| 4 | `Gender` | animal information | categorical |
| 5 | `Weight` | animal information | numeric |
| 6 | `Symptom_1` | symptoms | categorical |
| 7 | `Symptom_2` | symptoms | categorical |
| 8 | `Symptom_3` | symptoms | categorical |
| 9 | `Symptom_4` | symptoms | categorical |
| 10 | `Duration` | health measurement | numeric (days) |
| 11 | `Appetite_Loss` | symptoms | categorical |
| 12 | `Vomiting` | symptoms | categorical |
| 13 | `Diarrhea` | symptoms | categorical |
| 14 | `Coughing` | symptoms | categorical |
| 15 | `Labored_Breathing` | symptoms | categorical |
| 16 | `Lameness` | symptoms | categorical |
| 17 | `Skin_Lesions` | symptoms | categorical |
| 18 | `Nasal_Discharge` | symptoms | categorical |
| 19 | `Eye_Discharge` | symptoms | categorical |
| 20 | `Body_Temperature` | health measurement | numeric (Celsius) |
| 21 | `Heart_Rate` | health measurement | numeric |
| 22 | `Disease_Prediction` | **target** | categorical |

The sample rows in the original dataset include dogs, cats, cows and horses. The code
never assumes that list: the interface offers exactly the species found in the file.

---

## 4. Target definition

`Disease_Prediction` is the label to predict. It is removed from the feature matrix in
`data_loader.get_feature_target`, so it can never leak into the inputs.

The task is multi-class: the model chooses one disease label per record, and the
evaluation reports per-class precision, recall and F1 in addition to the global scores.

---

## 5. Data preprocessing

Everything below happens inside the project code, not by hand.

### 5.1 Text to numbers

| Column | Example entry | Converted to |
|--------|---------------|--------------|
| `Duration` | `"3 days"`, `"1 week"`, `"2 weeks"`, `"48 hours"`, `"1 month"` | days (week = 7, month = 30, year = 365, hour = 1/24). A bare number is read as days. |
| `Body_Temperature` | `"39.5°C"`, `"38.2 C"`, `"40.1"`, `"103 F"` | Celsius. Fahrenheit entries are converted rather than mixed in. |
| `Age`, `Weight`, `Heart_Rate` | `"12"`, `"12.5 kg"` | the number found in the text |

Unreadable entries become missing values and are listed in the dataset explorer under
"values that could not be parsed". They are never guessed.

### 5.2 Missing values and duplicates

* Numeric gaps: median of the training split.
* Categorical gaps: most frequent value of the training split.
* Duplicates: counted and reported, **not** silently deleted, because removing them
  changes the class distribution. The findings section discusses the effect.
* The only rows dropped are records with no target label, which cannot be used for
  supervised learning; the number dropped is reported.

### 5.3 Encoding and scaling

* All 16 categorical columns are one-hot encoded with
  `OneHotEncoder(handle_unknown="ignore")`, so an unseen breed or symptom at prediction
  time is ignored instead of crashing.
* `StandardScaler` is applied for Logistic Regression, KNN and SVM. Trees and Naive
  Bayes use the same pipeline without scaling, since scaling does not affect them.

### 5.4 Order of operations

1. Load and validate the CSV.
2. Parse text values, clean categorical strings (row-by-row, no statistics involved).
3. Split into 80 % training / 20 % test, stratified by disease class, `random_state=42`.
4. **Fit** imputers, encoders and scalers on the training split only.
5. Transform both splits with that fitted pipeline.
6. Tune and fit the six models on the training split.
7. Evaluate once on the test split.

---

## 6. Machine-learning algorithms

| Model | Why it is included | Needs scaling |
|-------|--------------------|---------------|
| **Logistic Regression** | linear baseline, calibrated probabilities | yes |
| **Decision Tree** | fully interpretable rule structure | no |
| **Random Forest** | usually the strongest on tabular data | no |
| **K-Nearest Neighbors** | non-parametric reference, no training phase | yes |
| **Support Vector Machine** | strong margins in high-dimensional spaces | yes |
| **Naive Bayes** | extremely fast baseline | no |

Class weights are set to `"balanced"` for Logistic Regression, Decision Tree, Random
Forest and SVM so rare diseases are not ignored. KNN and Naive Bayes have no class
weight option in scikit-learn; that limitation is stated rather than hidden.

Hyper-parameter search spaces live in `config.MODEL_PARAM_GRIDS` and are deliberately
small so the experiment finishes on a laptop:

| Model | Grid |
|-------|------|
| Logistic Regression | `C` in {0.1, 1, 10} |
| Decision Tree | `max_depth` in {None, 5, 10, 20} × `min_samples_leaf` in {1, 5} |
| Random Forest | `max_depth` in {None, 10, 20} × `min_samples_leaf` in {1, 3}, 200 trees |
| KNN | `n_neighbors` in {3, 5, 7, 11} × `weights` in {uniform, distance} |
| SVM | `C` in {1, 10}, RBF kernel, `probability=True` |
| Naive Bayes | `var_smoothing` in {1e-9, 1e-8} |

---

## 7. Experimental methodology

1. **Load and validate** the CSV: schema check, missing values, duplicates, species and
   disease distributions, numeric ranges, unusual values.
2. **Analyse class balance**: counts, percentages, majority and minority class,
   imbalance ratio, animal × disease cross-tabulation, symptom overlap, duplicate and
   conflicting-label checks.
3. **Split** once into 80/20, stratified, `random_state=42`, shared by all six models.
4. **Tune** each model with `GridSearchCV` (stratified k-fold, default 5) inside the
   training split, scoring by macro F1.
5. **Refit** the winning configuration on the whole training split
   (`refit=True` does this automatically).
6. **Evaluate** each model exactly once on the untouched test split.
7. **Record** metrics, timings, hyper-parameters and artefacts as JSON/CSV plus a
   `joblib` bundle used by the app.

If a class has fewer than two records, stratification is skipped; if it has fewer
records than the requested folds, the fold count is reduced. Either case is written to
the run notes instead of being hidden.

---

## 8. Evaluation metrics

For every model the project computes: accuracy, macro precision, macro recall, macro
F1, weighted F1, balanced accuracy, the confusion matrix, the full classification
report, per-class precision/recall/F1/support, one-vs-rest macro ROC-AUC (when
probabilities exist and the split allows it), training time and average inference time
per sample.

**What the differences mean**

* **Accuracy** = correct predictions / all predictions. Easy to read, but a model that
  always predicts the most common disease can score high while being useless.
* **Precision** (per class) = of the records predicted as disease X, how many really
  have X. Low precision means many false alarms.
* **Recall** (per class) = of the records that really have disease X, how many were
  found. Low recall means missed cases, which is the dangerous error in a medical
  setting.
* **F1** = the harmonic mean of precision and recall, so it is high only when both are
  reasonable.
* **Macro average** treats every class equally, so a rare disease counts as much as a
  common one. **Weighted average** weights by class size and therefore tracks accuracy.
  This project selects models by **macro F1** for that reason.
* **Balanced accuracy** = average per-class recall.
* **ROC-AUC (one-vs-rest, macro)** = how well the model ranks a random record of a given
  disease above records of other diseases. It needs probability outputs.

Edge cases are handled explicitly: a model without probabilities, a single-class test
split, or a class absent from the split yields `n/a` plus a reason, never a made-up
value.

---

## 9. Data leakage prevention

* The target column is dropped before any fitting.
* Imputers, encoders and scalers live inside a scikit-learn `Pipeline` and are fitted on
  the training split only. `tests/test_preprocessing.py` asserts that the scaler's means
  equal the training means and **not** the full-dataset means.
* Grid search runs on cross-validation folds created from the training split.
* The test split is used once, after the hyper-parameters are fixed.
* Saved models are tagged with the dataset fingerprint (path, size, modification time)
  and the settings; the app refuses to reuse them when either changed.

---

## 10. Class imbalance and dataset bias

* Class counts and percentages are computed from the loaded file; balance is never
  assumed.
* The imbalance ratio (largest class / smallest class) and the number of classes with
  fewer than 5 or 10 records are reported.
* Stratified splitting keeps the class proportions in both splits.
* Macro F1 and per-class recall are the headline metrics.
* Class weights are used where the algorithm supports them.
* The animal × disease cross-tabulation shows whether a disease only ever occurs for
  one species. If it does, a model can learn the species instead of the clinical
  pattern, and its score says nothing about diagnosing a different species.
* Oversampling is **not** applied by default. If you add it, it must happen inside the
  training folds only, never before the split and never on the test set.

---

## 11. Project structure

```
VeterinaryDiseaseClassifier/
├── VeterinaryDiseaseClassifier.pyproj   Visual Studio 2022 project
├── app.py                               Streamlit application (7 sections)
├── config.py                            all settings, including the dataset path
├── requirements.txt                     packages the code imports
├── README.md                            this file
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_loader.py                   reading, schema validation, summaries
│   ├── data_exploration.py              EDA, imbalance, leakage and overlap checks
│   ├── preprocessing.py                 value parsing, ColumnTransformer, split, CV
│   ├── model_training.py                the six models, grids, tuning
│   ├── evaluation.py                    metrics, confusion matrices, ROC, timing
│   ├── experiments.py                   end-to-end pipeline and persistence
│   ├── prediction.py                    input frame, warnings, model predictions
│   └── visualizations.py                reusable Plotly charts
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   ├── test_evaluation.py
│   └── test_experiments.py
├── data/README.md                       where your CSV lives (file not included)
├── models/README.md                     trained pipelines are written here
└── results/README.md                    metrics and JSON reports are written here
```

---

## 12. Required dependencies

`requirements.txt` lists exactly what the code imports:

```
numpy, pandas, scipy, scikit-learn, joblib, streamlit, plotly, pytest
```

They are already installed in your environment according to your message, so **nothing
needs to be installed**, and the project contains no script that installs anything.

---

## 13. Configuring the dataset path

`config.py` resolves the dataset path automatically, in this order:

1. the `VET_DATASET_PATH` environment variable, when it is set;
2. the local path `_LOCAL_DATASET_PATH`;
3. the copy inside `data/cleaned_animal_disease_prediction.csv`.

On your own machine nothing needs editing while the CSV stays where it is today. If you
move it, edit one line in `config.py`:

```python
_LOCAL_DATASET_PATH: Path = Path(r"D:\My Data\cleaned_animal_disease_prediction.csv")
```

Rules that keep it working:

* keep the `r` prefix so backslashes are not read as escape characters;
* keep the quotes so folder names with spaces work;
* give the full path including the file name and `.csv`;
* you can also paste a different path into the sidebar of the running app without
  editing the file.

If none of the three paths exists, the app does not crash: it prints the path it tried,
the reason, and the exact edit needed in `config.py`.

The file is only ever **read**. It is never moved, renamed, overwritten or copied.

---

## 14. Opening the project in Visual Studio 2022

1. Extract the ZIP so that the folder `VeterinaryDiseaseClassifier` sits somewhere you
   can write to (for example `D:\Projects\VeterinaryDiseaseClassifier`).
2. Start Visual Studio 2022 and choose **File → Open → Project/Solution**.
3. Select `VeterinaryDiseaseClassifier.pyproj` and open it.
4. If Visual Studio asks about the Python environment, choose your existing interpreter
   (the one that already has scikit-learn, streamlit and plotly).
5. Set `app.py` as the startup file if it is not already selected (it is declared in the
   project file). `Solution Explorer` shows `src`, `tests`, `data`, `models` and
   `results` as folders.
6. To run the tests from Visual Studio: **Test → Test Explorer**, or right-click the
   `tests` folder → **Run tests**. Visual Studio uses the same pytest files.

Working directory does not matter: every path in the project is built from
`config.PROJECT_ROOT` with `pathlib.Path`.

---

## 15. Running the Streamlit application

Open a terminal (Cmder, PowerShell or the Visual Studio terminal), go to the project
folder and run:

```bash
streamlit run app.py
```

The browser opens on the app. The seven tabs are:

1. **Overview** – objective, real dataset numbers, the six algorithms, methodology, and
   a summary of the results once they exist.
2. **Dataset explorer** – shape, columns, preview, missing values, duplicates, numeric
   and categorical summaries, distributions, correlation heatmap, animal × disease
   heatmap, data-quality notes.
3. **Model comparison** – metrics table, one chart per metric, confusion matrices,
   classification reports, per-class table, training/inference time, ROC curves, and a
   plain statement of which model did best here.
4. **Prediction** – the interactive playground. Choose the species, type a breed, enter
   age, weight, heart rate, pick symptoms, type a duration such as `3 days` and a
   temperature such as `39.5`, then press **Predict disease** to see every model's
   answer, its class probabilities and how often the models agree. Values outside the
   training range, or categories never seen in training, produce a warning.
5. **Algorithms** – each of the six explained in plain English with its idea, mechanics,
   hyper-parameters, advantages, disadvantages and fit for this dataset.
6. **Preprocessing** – every cleaning and leakage-prevention step.
7. **Findings** – dataset summary, model ranking, best model with supporting metrics,
   efficiency comparison, limitations and a conclusion written from the measured
   numbers.

Training starts only when you press **Train / retrain the six models** in the sidebar.
The run is cached and saved, so the other tabs and later visits reuse it instead of
retraining on every click.

---

### 15.1 Deploying it (Streamlit Community Cloud)

The app runs unchanged on a host; only the location of the CSV differs.

1. Put the CSV at `data/cleaned_animal_disease_prediction.csv`. `config.py` picks it up
   automatically whenever the local Windows path does not exist. `.gitignore` lets
   exactly that one file through, so it can be committed.
2. Push the project folder to a GitHub repository.
3. On share.streamlit.io choose **New app**, pick the repository, set the main file to
   `app.py` and deploy. `requirements.txt` is already there, so no extra configuration
   is needed.
4. Open the deployed URL and press **Train / retrain the six models** in the sidebar.
   Training runs on the host: the first run takes a few minutes, later visits reuse the
   cached run.
5. A deployed app is public, and the CSV sits in the repository, so keep the repository
   private if the data should not be shared, and share the app link rather than the
   repository.

No absolute Windows path is used at run time, so nothing else needs changing.

---

## 16. Running the tests

From the project folder:

```bash
pytest
```

or a single file:

```bash
pytest tests/test_preprocessing.py -v
```

The tests use small synthetic fixtures created inside the test files. They check the
loader and schema validation, duration and temperature parsing, missing-value handling,
encoding of unseen categories, feature dimensions, the split, all six models fitting and
predicting with finite probabilities, metric calculations including edge cases, and the
experiment pipeline including saving, reloading and reproducibility.

These fixtures are **software test data**, not dataset records, and no number from them
is reported as a result.

---

## 17. How to interpret the results

* Start with **macro F1** and **balanced accuracy**; they show whether rare diseases are
  being learned.
* Read the **per-class table** to see which diseases are missed. A high accuracy with a
  class at recall 0 means that class is effectively unmodelled.
* Compare **accuracy** with **balanced accuracy**. A large gap is a direct measure of how
  much the imbalance flatters the model.
* Use the **confusion matrix** to see which diseases are confused with each other; that
  is where a clinician would look first.
* Use the **timing charts** to judge the cost of each model. A model that is 1 % better
  but 50× slower is a different engineering decision.
* Treat the ranking as valid for this dataset, this split and these settings.

---

## 18. Limitations

* The dataset is a public cleaned dataset of unknown clinical provenance. The models are
  **not** a validated diagnostic system and must never be used to make decisions about a
  real animal.
* Records may be duplicated, synthetic or inconsistently labelled. The explorer reports
  duplicates and conflicting-label counts; it does not silently clean them away.
* Classes are imbalanced, and a single 80/20 split carries sampling noise. Repeated
  cross-validation would give tighter estimates.
* Hyper-parameter grids are small on purpose so the experiment runs on a laptop; the
  scores are not the ceiling for these algorithms.
* Diseases that occur for a single species let a model learn the species instead of the
  symptoms. The animal × disease heatmap makes that visible.
* Gaussian Naive Bayes assumes normally distributed continuous features and independent
  symptoms; both assumptions are only approximately true here.
* The four symptom columns can repeat the same value, which duplicates information.
* The app only knows the species and disease labels present in the training data. It
  cannot predict anything outside that set, and it says so.
* The ZIP contains no dataset, no trained model and no result file: those are created on
  your machine from your data.

---

## 19. What was executed while building this project

The project was generated in an environment without scikit-learn, streamlit, joblib or
pytest, and installing packages there was explicitly forbidden. What could be checked
without them was checked:

* all 23 Python files compile, and every module imports;
* the parsing helpers were run directly: `3 days`, `1 week`, `2 weeks`, `48 hours`,
  `1 month`, `39.5°C`, `38,5 C` and `101.3 F` (converted to 38.5) all produce the
  expected numbers;
* the loader and the whole exploratory report ran end to end on a small synthetic file
  used only as a software fixture. No result in this document comes from it;
* every app section was rendered through a harness that stands in for Streamlit, twice:
  once with no results and once with a filled results object. Overview, dataset
  explorer, model comparison, prediction, algorithms, preprocessing and findings all
  render without error.

Not executed: `pytest`, real training, real metrics, and the Streamlit UI itself. Run
`pytest` and `streamlit run app.py` on your machine, where the dependencies exist, to
execute those for real.


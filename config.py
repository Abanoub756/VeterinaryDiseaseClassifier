"""Central configuration for the VeterinaryDiseaseClassifier project.

Every tunable value lives here so that no settings are scattered across the
code base.  The most important entry is ``DATASET_PATH``: change it once and
every module (experiments, Streamlit app, tests) picks up the new location.

Nothing in this file reads the dataset; it only checks whether the file exists,
so it is safe to import from anywhere, including inside tests.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Project locations
# ---------------------------------------------------------------------------

#: Root of the project, derived from this file so that the working directory
#: never matters.  Works on Windows, Linux and macOS.
PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Local dataset configuration  <-- EDIT THIS PATH
# ---------------------------------------------------------------------------

#: The path you use on your own machine.  Edit this line if your CSV lives
#: somewhere else.  Keep the ``r`` prefix (raw string) so that backslashes are
#: not treated as escape characters, and keep the quotes so that folder names
#: containing spaces work::
#:
#:     _LOCAL_DATASET_PATH = Path(r"D:\My Data\cleaned_animal_disease_prediction.csv")
_LOCAL_DATASET_PATH: Path = Path(
    r"D:\Last year 2026-2027\1st term\Machine Learning\Project"
    r"\cleaned_animal_disease_prediction.csv"
)

#: Copy of the dataset kept inside the project.  Used automatically when the
#: app runs somewhere that cannot see your local disk, such as a deployed
#: Streamlit app: put the CSV in ``data/`` and it is found without any edit.
BUNDLED_DATASET_PATH: Path = DATA_DIR / "cleaned_animal_disease_prediction.csv"


def _default_dataset_path() -> Path:
    """Return the dataset path that exists, without reading the file itself.

    Priority: the ``VET_DATASET_PATH`` environment variable, then the local
    Windows path, then the copy inside ``data/``.  When none of them exists the
    local path is returned so the app can print a helpful error.
    """
    override = os.environ.get("VET_DATASET_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    candidates = [
        _LOCAL_DATASET_PATH,
        BUNDLED_DATASET_PATH,
        PROJECT_ROOT / "cleaned_animal_disease_prediction.csv",
    ]
    candidates += sorted(DATA_DIR.glob("*.csv"))
    candidates += sorted(PROJECT_ROOT.glob("*.csv"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return _LOCAL_DATASET_PATH


#: The path every module uses.  Resolved once at import time; the sidebar of the
#: Streamlit app can override it for a single session.
DATASET_PATH: Path = _default_dataset_path()

#: Encodings tried in order when reading the CSV.  ``utf-8-sig`` also accepts
#: plain UTF-8 and strips a byte-order mark, which Excel sometimes adds.
CSV_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")

# ---------------------------------------------------------------------------
# Dataset schema
# ---------------------------------------------------------------------------

TARGET_COLUMN: str = "Disease_Prediction"

#: The 22 columns of the dataset, in the documented order.
DATASET_COLUMNS: list[str] = [
    "Animal_Type",
    "Breed",
    "Age",
    "Gender",
    "Weight",
    "Symptom_1",
    "Symptom_2",
    "Symptom_3",
    "Symptom_4",
    "Duration",
    "Appetite_Loss",
    "Vomiting",
    "Diarrhea",
    "Coughing",
    "Labored_Breathing",
    "Lameness",
    "Skin_Lesions",
    "Nasal_Discharge",
    "Eye_Discharge",
    "Body_Temperature",
    "Heart_Rate",
    "Disease_Prediction",
]

#: Columns converted to numbers before modelling.
NUMERIC_FEATURES: list[str] = [
    "Age",
    "Weight",
    "Duration",
    "Body_Temperature",
    "Heart_Rate",
]

#: Columns treated as categories and one-hot encoded.
CATEGORICAL_FEATURES: list[str] = [
    "Animal_Type",
    "Breed",
    "Gender",
    "Symptom_1",
    "Symptom_2",
    "Symptom_3",
    "Symptom_4",
    "Appetite_Loss",
    "Vomiting",
    "Diarrhea",
    "Coughing",
    "Labored_Breathing",
    "Lameness",
    "Skin_Lesions",
    "Nasal_Discharge",
    "Eye_Discharge",
]

#: Model inputs = every dataset column except the target, in dataset order.
#: ``Disease_Prediction`` is therefore never used as an input feature.
FEATURE_COLUMNS: list[str] = [c for c in DATASET_COLUMNS if c != TARGET_COLUMN]

#: Unit used after converting ``Duration`` values such as "2 weeks".
DURATION_UNIT: str = "days"

#: Unit used after converting ``Body_Temperature`` values such as "39.5 C".
TEMPERATURE_UNIT: str = "celsius"

# ---------------------------------------------------------------------------
# Experiment defaults
# ---------------------------------------------------------------------------

RANDOM_SEED: int = 42
TEST_SIZE: float = 0.2          # 80 % train / 20 % test
CV_FOLDS: int = 5
CV_SCORING: str = "f1_macro"    # robust when disease classes are imbalanced
N_JOBS: int = 1                 # 1 = single process, safest on Windows

#: Columns whose values are checked for unusual ranges during exploration.
UNUSUAL_VALUE_RULES: dict[str, tuple[float | None, float | None]] = {
    # column: (plausible minimum, plausible maximum)
    "Age": (0.0, 40.0),
    "Weight": (0.1, 1500.0),
    "Duration": (0.0, 365.0),
    "Body_Temperature": (30.0, 45.0),
    "Heart_Rate": (20.0, 300.0),
}

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

EXPERIMENT_RESULTS_PATH: Path = RESULTS_DIR / "experiment_results.json"
METRICS_TABLE_PATH: Path = RESULTS_DIR / "model_metrics.csv"
PER_CLASS_METRICS_PATH: Path = RESULTS_DIR / "per_class_metrics.csv"
SETTINGS_SNAPSHOT_PATH: Path = RESULTS_DIR / "experiment_settings.json"
MODEL_BUNDLE_PATH: Path = MODELS_DIR / "trained_models.joblib"

# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

MODEL_NAMES: list[str] = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "K-Nearest Neighbors",
    "Support Vector Machine",
    "Naive Bayes",
]

#: Hyper-parameter search spaces.  Keys are prefixed with ``classifier__``
#: because every model is wrapped in a scikit-learn ``Pipeline`` whose final
#: step is called ``classifier``.  Grids are deliberately small so that the
#: whole experiment finishes in a reasonable time on a laptop.
MODEL_PARAM_GRIDS: dict[str, dict[str, list]] = {
    "Logistic Regression": {
        "classifier__C": [0.1, 1.0, 10.0],
    },
    "Decision Tree": {
        "classifier__max_depth": [None, 5, 10, 20],
        "classifier__min_samples_leaf": [1, 5],
    },
    "Random Forest": {
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_leaf": [1, 3],
    },
    "K-Nearest Neighbors": {
        "classifier__n_neighbors": [3, 5, 7, 11],
        "classifier__weights": ["uniform", "distance"],
    },
    "Support Vector Machine": {
        "classifier__C": [1.0, 10.0],
        "classifier__gamma": ["scale"],
    },
    "Naive Bayes": {
        "classifier__var_smoothing": [1e-9, 1e-8],
    },
}

#: Reduced grids used when ``fast_mode`` is on (Streamlit demo, unit tests).
FAST_PARAM_GRIDS: dict[str, dict[str, list]] = {
    "Logistic Regression": {"classifier__C": [1.0]},
    "Decision Tree": {"classifier__max_depth": [10], "classifier__min_samples_leaf": [1]},
    "Random Forest": {"classifier__max_depth": [10], "classifier__min_samples_leaf": [1]},
    "K-Nearest Neighbors": {"classifier__n_neighbors": [5], "classifier__weights": ["uniform"]},
    "Support Vector Machine": {"classifier__C": [1.0], "classifier__gamma": ["scale"]},
    "Naive Bayes": {"classifier__var_smoothing": [1e-9]},
}


@dataclass(frozen=True)
class ExperimentSettings:
    """Reproducible settings for one experiment run.

    The Streamlit app caches on :meth:`key`, so changing the seed, the split,
    the number of folds or the tuning mode always produces a fresh model set
    instead of silently reusing stale models.
    """

    random_seed: int = RANDOM_SEED
    test_size: float = TEST_SIZE
    cv_folds: int = CV_FOLDS
    scoring: str = CV_SCORING
    n_jobs: int = N_JOBS
    tune_hyperparameters: bool = True
    fast_mode: bool = False

    def to_dict(self) -> dict:
        """Return the settings as a plain dictionary."""
        return asdict(self)

    def key(self) -> str:
        """Return a stable string used as a cache key."""
        return json.dumps(self.to_dict(), sort_keys=True)


def ensure_directories() -> None:
    """Create the output directories if they do not exist yet."""
    for directory in (DATA_DIR, MODELS_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

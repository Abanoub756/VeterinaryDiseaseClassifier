"""Source package for the VeterinaryDiseaseClassifier project.

Modules
-------
data_loader      : read and validate the CSV dataset.
data_exploration : exploratory statistics and data-quality checks.
preprocessing    : text-to-number parsing, encoders, scalers, splitters.
model_training   : the six classifiers and their hyper-parameter search.
evaluation       : metrics, confusion matrices, ROC data, timing.
experiments      : the end-to-end pipeline and its persistence.
prediction       : turn user input into predictions from trained pipelines.
visualizations   : reusable Plotly charts built from real data.
"""

from __future__ import annotations

__all__ = [
    "data_loader",
    "data_exploration",
    "preprocessing",
    "model_training",
    "evaluation",
    "experiments",
    "prediction",
    "visualizations",
]

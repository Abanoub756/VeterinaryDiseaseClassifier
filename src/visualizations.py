"""Reusable Plotly charts.

Every function takes real data - a loaded dataset frame or an evaluation
result - and returns a ``plotly.graph_objects.Figure``.  No function invents
values, and empty input produces an explanatory placeholder figure instead of
an error, so the Streamlit page never breaks.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from src import preprocessing

__all__ = [
    "disease_distribution_chart",
    "animal_type_distribution_chart",
    "numeric_distribution_chart",
    "numeric_overview_chart",
    "missing_values_chart",
    "correlation_heatmap",
    "class_imbalance_chart",
    "animal_disease_heatmap",
    "model_metric_chart",
    "confusion_matrix_chart",
    "roc_curves_chart",
    "timing_chart",
    "probability_chart",
]

_ACCENT = "#2E6F95"


def _placeholder(message: str) -> go.Figure:
    """Return an empty figure carrying an explanation."""
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        showarrow=False,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        font={"size": 14, "color": "#555555"},
    )
    figure.update_layout(
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=320,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
    )
    return figure


def disease_distribution_chart(
    frame: pd.DataFrame,
    target_column: str = config.TARGET_COLUMN,
) -> go.Figure:
    """Bar chart of how many records each disease class has."""
    if frame is None or frame.empty or target_column not in frame.columns:
        return _placeholder("No disease labels are available yet.")
    counts = frame[target_column].astype("object").value_counts(dropna=False)
    data = pd.DataFrame({"disease": counts.index.astype(str), "records": counts.to_numpy()})
    data = data.sort_values("records", ascending=True)
    figure = px.bar(
        data,
        x="records",
        y="disease",
        orientation="h",
        text="records",
        title="Records per disease class",
        color_discrete_sequence=[_ACCENT],
    )
    figure.update_layout(
        height=max(360, 22 * len(data) + 120),
        yaxis_title="Disease class",
        xaxis_title="Number of records",
        margin={"l": 10, "r": 20, "t": 50, "b": 20},
    )
    return figure


def animal_type_distribution_chart(frame: pd.DataFrame) -> go.Figure:
    """Bar chart of the animal species present in the data."""
    if frame is None or frame.empty or "Animal_Type" not in frame.columns:
        return _placeholder("The Animal_Type column is not available.")
    counts = frame["Animal_Type"].astype("object").value_counts(dropna=False)
    data = pd.DataFrame({"animal": counts.index.astype(str), "records": counts.to_numpy()})
    figure = px.bar(
        data,
        x="animal",
        y="records",
        text="records",
        title="Records per animal type",
        color_discrete_sequence=["#7A9E7E"],
    )
    figure.update_layout(xaxis_title="Animal type", yaxis_title="Number of records", height=380)
    return figure


def numeric_distribution_chart(frame: pd.DataFrame, column: str) -> go.Figure:
    """Histogram of one numeric feature after value parsing."""
    if frame is None or frame.empty or column not in frame.columns:
        return _placeholder(f"The column {column} is not available.")
    cleaned, _ = preprocessing.coerce_numeric_columns(frame, [column])
    series = cleaned[column].dropna()
    if series.empty:
        return _placeholder(f"No numeric values could be read from {column}.")
    figure = px.histogram(
        x=series,
        nbins=min(40, max(10, int(series.nunique()))),
        title=f"Distribution of {column}",
        color_discrete_sequence=[_ACCENT],
    )
    figure.update_layout(xaxis_title=column, yaxis_title="Records", height=340, bargap=0.05)
    return figure


def numeric_overview_chart(frame: pd.DataFrame) -> go.Figure:
    """Box plots of all numeric features side by side."""
    if frame is None or frame.empty:
        return _placeholder("No dataset is loaded yet.")
    columns = [c for c in config.NUMERIC_FEATURES if c in frame.columns]
    if not columns:
        return _placeholder("No numeric feature columns are available.")
    cleaned, _ = preprocessing.coerce_numeric_columns(frame, columns)
    figure = make_subplots(rows=1, cols=len(columns), subplot_titles=columns)
    for index, column in enumerate(columns, start=1):
        values = cleaned[column].dropna()
        if values.empty:
            continue
        figure.add_trace(
            go.Box(y=values, name=column, marker_color=_ACCENT, showlegend=False),
            row=1,
            col=index,
        )
    figure.update_layout(
        height=380,
        title="Numeric feature ranges (after parsing)",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return figure


def missing_values_chart(frame: pd.DataFrame) -> go.Figure:
    """Bar chart of missing values per column."""
    if frame is None or frame.empty:
        return _placeholder("No dataset is loaded yet.")
    counts = frame.isna().sum()
    counts = counts[counts > 0]
    if counts.empty:
        return _placeholder("This dataset has no missing values.")
    data = pd.DataFrame({"column": counts.index.astype(str), "missing": counts.to_numpy()})
    data["percent"] = (data["missing"] / len(frame) * 100).round(2)
    data = data.sort_values("missing", ascending=True)
    figure = px.bar(
        data,
        x="missing",
        y="column",
        orientation="h",
        text="percent",
        title="Missing values per column (label = % of rows)",
        color_discrete_sequence=["#C46A4A"],
    )
    figure.update_layout(
        height=max(320, 22 * len(data) + 120),
        xaxis_title="Missing records",
        yaxis_title="",
    )
    return figure


def correlation_heatmap(frame: pd.DataFrame) -> go.Figure:
    """Correlation heatmap of the numeric features.

    Correlations are computed on the parsed numeric columns only; categorical
    columns are one-hot encoded elsewhere and are not mixed in here.
    """
    if frame is None or frame.empty:
        return _placeholder("No dataset is loaded yet.")
    columns = [c for c in config.NUMERIC_FEATURES if c in frame.columns]
    if len(columns) < 2:
        return _placeholder("At least two numeric features are needed for a correlation heatmap.")
    cleaned, _ = preprocessing.coerce_numeric_columns(frame, columns)
    matrix = cleaned[columns].corr(numeric_only=True)
    figure = px.imshow(
        matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation between numeric features (Pearson)",
        aspect="auto",
    )
    figure.update_layout(height=420, margin={"l": 20, "r": 20, "t": 60, "b": 20})
    return figure


def class_imbalance_chart(counts: Mapping[str, int] | pd.Series) -> go.Figure:
    """Bar chart of class counts with the percentage of the dataset on hover."""
    if counts is None:
        return _placeholder("No class distribution is available.")
    series = pd.Series(counts, dtype="float64").dropna()
    if series.empty:
        return _placeholder("No class distribution is available.")
    total = float(series.sum())
    data = pd.DataFrame(
        {
            "disease": [str(index) for index in series.index],
            "records": series.to_numpy(),
            "percent": (series.to_numpy() / total * 100).round(2),
        }
    ).sort_values("records", ascending=False)
    figure = px.bar(
        data,
        x="disease",
        y="records",
        text="records",
        hover_data={"percent": ":.2f"},
        title="Disease class balance",
        color_discrete_sequence=[_ACCENT],
    )
    figure.update_layout(
        xaxis_title="Disease class",
        yaxis_title="Records",
        height=420,
        xaxis={"categoryorder": "total descending"},
    )
    return figure


def animal_disease_heatmap(crosstab: pd.DataFrame) -> go.Figure:
    """Heatmap of Animal_Type against Disease_Prediction."""
    if crosstab is None or crosstab.empty:
        return _placeholder("The animal/disease cross-tabulation is not available.")
    figure = px.imshow(
        crosstab,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        title="Animal type against disease class (record counts)",
    )
    figure.update_layout(
        height=max(360, 40 * len(crosstab) + 160),
        xaxis_title="Disease class",
        yaxis_title="Animal type",
        margin={"l": 20, "r": 20, "t": 60, "b": 40},
    )
    return figure


def model_metric_chart(
    metrics: pd.DataFrame,
    metric: str,
    title: str | None = None,
) -> go.Figure:
    """Bar chart comparing one metric across the models."""
    if metrics is None or metrics.empty or metric not in metrics.columns:
        return _placeholder(f"No {metric} results are available yet.")
    data = metrics.loc[:, ["model", metric]].dropna()
    if data.empty:
        return _placeholder(f"No model produced a value for {metric}.")
    data = data.sort_values(metric, ascending=True)
    figure = px.bar(
        data,
        x=metric,
        y="model",
        orientation="h",
        text=metric,
        title=title or f"{metric} by model",
        color_discrete_sequence=[_ACCENT],
    )
    figure.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    upper = max(1.0, float(data[metric].max()) * 1.15)
    figure.update_layout(
        height=max(340, 42 * len(data) + 120),
        xaxis={"range": [0, upper]},
        xaxis_title=metric,
        yaxis_title="",
        margin={"l": 10, "r": 40, "t": 50, "b": 20},
    )
    return figure


def confusion_matrix_chart(
    matrix: Sequence[Sequence[int]],
    labels: Sequence[str],
    title: str = "Confusion matrix",
) -> go.Figure:
    """Heatmap of a confusion matrix with counts printed in each cell."""
    if matrix is None or labels is None or len(labels) == 0:
        return _placeholder("No confusion matrix is available.")
    figure = px.imshow(
        np.asarray(matrix),
        x=list(labels),
        y=list(labels),
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        title=title,
    )
    figure.update_layout(
        xaxis_title="Predicted class",
        yaxis_title="True class",
        height=max(400, 40 * len(labels) + 160),
        margin={"l": 20, "r": 20, "t": 60, "b": 60},
    )
    return figure


def roc_curves_chart(curves: Mapping[str, Mapping[str, object]], title: str) -> go.Figure:
    """One-vs-rest ROC curves for the classes of a single model."""
    if not curves:
        return _placeholder("ROC curves are not available for this model.")
    figure = go.Figure()
    colors = px.colors.qualitative.Plotly
    for index, (label, data) in enumerate(curves.items()):
        figure.add_trace(
            go.Scatter(
                x=data["fpr"],
                y=data["tpr"],
                mode="lines",
                name=f"{label} (AUC {data['auc']:.3f})",
                line={"color": colors[index % len(colors)]},
            )
        )
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance",
            line={"color": "#999999", "dash": "dash"},
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        height=460,
        legend={"font": {"size": 10}},
    )
    return figure


def timing_chart(metrics: pd.DataFrame, column: str, title: str) -> go.Figure:
    """Bar chart for a timing column (training or inference)."""
    if metrics is None or metrics.empty or column not in metrics.columns:
        return _placeholder("No timing results are available yet.")
    data = metrics.loc[:, ["model", column]].dropna()
    if data.empty:
        return _placeholder("No timing results are available yet.")
    data = data.sort_values(column, ascending=True)
    figure = px.bar(
        data,
        x=column,
        y="model",
        orientation="h",
        text=column,
        title=title,
        color_discrete_sequence=["#8A7CA8"],
    )
    figure.update_traces(texttemplate="%{text:.3g}", textposition="outside")
    figure.update_layout(
        height=max(340, 42 * len(data) + 120),
        xaxis_title=column.replace("_", " "),
        yaxis_title="",
        margin={"l": 10, "r": 40, "t": 50, "b": 20},
    )
    return figure


def probability_chart(probabilities: Mapping[str, float], title: str) -> go.Figure:
    """Horizontal bar chart of the class probabilities from one model."""
    if not probabilities:
        return _placeholder("This model does not provide class probabilities.")
    series = pd.Series(probabilities, dtype="float64").sort_values()
    data = pd.DataFrame({"class": [str(i) for i in series.index], "probability": series.to_numpy()})
    figure = px.bar(
        data,
        x="probability",
        y="class",
        orientation="h",
        text="probability",
        title=title,
        color_discrete_sequence=[_ACCENT],
    )
    figure.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    figure.update_layout(
        height=max(300, 30 * len(data) + 120),
        xaxis={"range": [0, 1.05]},
        xaxis_title="Probability",
        yaxis_title="",
        margin={"l": 10, "r": 40, "t": 50, "b": 20},
    )
    return figure

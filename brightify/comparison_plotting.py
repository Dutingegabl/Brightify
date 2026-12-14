"""Plot results written by the subsample comparison script."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import pandas as pd


def _selection_values(selection: Any) -> list[Any]:
    if isinstance(selection, (str, bytes)) or not isinstance(selection, Iterable):
        return [selection]
    values = list(selection)
    if not values:
        raise ValueError("A dimension selection must contain at least one value.")
    return values


def _sort_for_plot(series: pd.DataFrame, x_axis: str) -> pd.DataFrame:
    if pd.api.types.is_numeric_dtype(series[x_axis]):
        return series.sort_values(x_axis, kind="stable")
    return series


def plot_comparison_results(
    csv_path: str | Path,
    *,
    x_axis: str = "subsample_size",
    filters: Mapping[str, Any] | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (10, 6),
    marker: str = "o",
) -> tuple[Figure, Axes]:
    """Plot comparison scores from a CSV produced by the sweep script.

    ``x_axis`` may be any CSV column other than ``score``. ``filters`` maps
    other dimension columns to one value or an iterable of values to include.
    Every unfiltered dimension is split into separate plotted series, so
    selecting multiple kernels, for example, draws one series per kernel.

    For example, ``filters={"metric": "wasserstein_distance",
    "bandwidth_method": "silv", "kernel": ["gaussian", "box"]}`` plots the
    selected metric and method with one series for each kernel.

    Returns the editable figure and axes without displaying them.
    """
    results = pd.read_csv(csv_path)
    required_columns = {"score", x_axis}
    missing_columns = required_columns.difference(results.columns)
    if missing_columns:
        raise ValueError(
            f"Comparison CSV is missing required column(s): "
            f"{sorted(missing_columns)!r}."
        )
    if x_axis == "score":
        raise ValueError("x_axis must be a dimension column; score is the y-axis.")

    dimension_columns = [
        column for column in results.columns if column not in {x_axis, "score"}
    ]
    filters = {} if filters is None else filters
    unknown_dimensions = set(filters).difference(dimension_columns)
    if unknown_dimensions:
        raise ValueError(
            f"Unknown filter dimension(s): {sorted(unknown_dimensions)!r}. "
            f"Available dimensions: {dimension_columns!r}."
        )

    selected = results
    for dimension, selection in filters.items():
        values = _selection_values(selection)
        selected = selected.loc[selected[dimension].isin(values)]
    if selected.empty:
        raise ValueError("No comparison rows match the requested dimension filters.")

    selected = selected.copy()
    selected["score"] = pd.to_numeric(selected["score"], errors="raise")
    if selected[x_axis].isna().any():
        raise ValueError(f"x_axis column {x_axis!r} contains missing values.")

    if ax is None:
        figure, ax = plt.subplots(figsize=figsize)
    else:
        figure = ax.figure

    if dimension_columns:
        grouped = selected.groupby(dimension_columns, dropna=False, sort=False)
        for values, series in grouped:
            if not isinstance(values, tuple):
                values = (values,)
            label = " | ".join(
                f"{dimension}={value}"
                for dimension, value in zip(dimension_columns, values)
            )
            series = _sort_for_plot(series, x_axis)
            ax.plot(series[x_axis], series["score"], marker=marker, label=label)
        ax.legend(title="Series")
    else:
        selected = _sort_for_plot(selected, x_axis)
        ax.plot(selected[x_axis], selected["score"], marker=marker)

    ax.set_xlabel(x_axis)
    ax.set_ylabel("Metric value")
    ax.set_title(f"Comparison score by {x_axis}")
    ax.grid(True, alpha=0.3)
    figure.tight_layout()
    return figure, ax

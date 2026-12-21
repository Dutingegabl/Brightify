"""Plot results written by the subsample comparison script."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import pandas as pd

ValueColumn = Literal["raw", "norm01"]
ComparisonSource = str | Path | pd.DataFrame
_VALID_VALUE_COLUMNS: tuple[str, ...] = ("raw", "norm01")
_RESERVED_NON_DIM_COLUMNS: frozenset[str] = frozenset({"raw", "norm01"})


@dataclass(frozen=True)
class PlotStyle:
    """Visual styling options for comparison plots."""

    figsize: tuple[float, float] = (10.0, 6.0)
    marker: str = "o"
    linestyle: str = "-"
    linewidth: float = 1.75
    alpha: float = 0.9
    grid_alpha: float = 0.3
    legend_title: str = "Series"
    compact_labels: bool = True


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


def _format_series_label(
    dimension_columns: Sequence[str],
    values: tuple[Any, ...],
) -> str:
    return " | ".join(f"{dim}={val}" for dim, val in zip(dimension_columns, values))


def _format_context_subtitle(
    selected: pd.DataFrame,
    dimension_columns: Sequence[str],
    varying_dims: Sequence[str],
) -> str:
    """Summarize fixed/constant dimensions (such as `columns` and `metric`) shown in the plot."""
    varying_set = set(varying_dims)
    priority = [d for d in ("columns", "metric") if d in dimension_columns and d not in varying_set]
    others = [d for d in dimension_columns if d not in varying_set and d not in priority]

    parts: list[str] = []
    for dim in [*priority, *others]:
        unique_vals = selected[dim].unique().tolist()
        if len(unique_vals) == 1:
            parts.append(f"{dim}={unique_vals[0]}")
    return " | ".join(parts)


def _validate_comparison_dataframe(results: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(results, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(results).__name__}.")
    missing = _RESERVED_NON_DIM_COLUMNS.difference(results.columns)
    if missing:
        raise ValueError(
            f"Comparison data is missing required value column(s): "
            f"{sorted(missing)!r}. Expected both 'raw' and 'norm01'."
        )
    return results.copy()


def load_comparison_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a sweep results CSV and validate presence of ``raw`` and ``norm01`` columns."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Comparison CSV does not exist: {path}")

    results = pd.read_csv(path)
    return _validate_comparison_dataframe(results)


def load_comparison_source(source: ComparisonSource) -> pd.DataFrame:
    """Load comparison results from a CSV path or validate an in-memory DataFrame."""
    if isinstance(source, pd.DataFrame):
        return _validate_comparison_dataframe(source)
    if isinstance(source, (str, Path)):
        return load_comparison_csv(source)
    raise TypeError(
        f"Expected a CSV path or pandas DataFrame for source, got {type(source).__name__}."
    )


def filter_comparison_results(
    results: pd.DataFrame,
    *,
    x_axis: str = "subsample_size",
    filters: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Validate axes/filters and return matching rows without mutating ``results``."""
    if x_axis in _RESERVED_NON_DIM_COLUMNS:
        raise ValueError(
            f"x_axis cannot be a value column ({sorted(_RESERVED_NON_DIM_COLUMNS)!r}); "
            f"choose a dimension column such as 'subsample_size'."
        )
    if x_axis not in results.columns:
        raise ValueError(
            f"Comparison data is missing required x_axis column {x_axis!r}. "
            f"Available columns: {list(results.columns)!r}."
        )

    dimension_columns = [
        col for col in results.columns if col not in _RESERVED_NON_DIM_COLUMNS.union({x_axis})
    ]
    active_filters = {} if filters is None else dict(filters)
    unknown_dimensions = set(active_filters).difference(dimension_columns)
    if unknown_dimensions:
        raise ValueError(
            f"Unknown filter dimension(s): {sorted(unknown_dimensions)!r}. "
            f"Available dimensions: {dimension_columns!r}."
        )

    selected = results
    for dimension, selection in active_filters.items():
        allowed = _selection_values(selection)
        matched = selected[dimension].isin(allowed)
        if not matched.any() and pd.api.types.is_numeric_dtype(selected[dimension]):
            numeric_vals = []
            for item in allowed:
                try:
                    numeric_vals.append(float(item))
                except (TypeError, ValueError):
                    pass
            if numeric_vals:
                matched = selected[dimension].astype(float).isin(numeric_vals)
        selected = selected.loc[matched]

    if selected.empty:
        raise ValueError("No comparison rows match the requested dimension filters.")

    selected = selected.copy()
    for col in ("raw", "norm01"):
        selected[col] = pd.to_numeric(selected[col], errors="raise")
    if selected[x_axis].isna().any():
        raise ValueError(f"x_axis column {x_axis!r} contains missing values.")

    return selected


def _plot_from_dataframe(
    selected: pd.DataFrame,
    dimension_columns: Sequence[str],
    *,
    value_column: ValueColumn = "norm01",
    x_axis: str = "subsample_size",
    ax: Axes | None = None,
    style: PlotStyle | None = None,
    figsize: tuple[float, float] | None = None,
    marker: str | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    if value_column not in _VALID_VALUE_COLUMNS:
        raise ValueError(
            f"Invalid value_column={value_column!r}; expected one of {_VALID_VALUE_COLUMNS!r}."
        )

    base_style = style if style is not None else PlotStyle()
    resolved_figsize = figsize if figsize is not None else base_style.figsize
    resolved_marker = marker if marker is not None else base_style.marker

    varying_dims = [
        col for col in dimension_columns if selected[col].nunique(dropna=False) > 1
    ]

    if ax is None:
        figure, ax = plt.subplots(figsize=resolved_figsize)
    else:
        figure = ax.figure

    if varying_dims:
        grouped = selected.groupby(varying_dims, dropna=False, sort=False)
        for group_key, series in grouped:
            values = group_key if isinstance(group_key, tuple) else (group_key,)
            label = _format_series_label(varying_dims, values)
            ordered = _sort_for_plot(series, x_axis)
            ax.plot(
                ordered[x_axis],
                ordered[value_column],
                marker=resolved_marker,
                linestyle=base_style.linestyle,
                linewidth=base_style.linewidth,
                alpha=base_style.alpha,
                label=label,
            )
        ax.legend(title=base_style.legend_title)
    else:
        ordered = _sort_for_plot(selected, x_axis)
        single_label = _format_context_subtitle(selected, dimension_columns, [])
        ax.plot(
            ordered[x_axis],
            ordered[value_column],
            marker=resolved_marker,
            linestyle=base_style.linestyle,
            linewidth=base_style.linewidth,
            alpha=base_style.alpha,
            label=single_label or None,
        )
        if single_label:
            ax.legend(title=base_style.legend_title)

    context = _format_context_subtitle(selected, dimension_columns, varying_dims)
    base_title = title if title is not None else f"{value_column} by {x_axis}"
    full_title = f"{base_title}\n[{context}]" if context else base_title

    y_label = (
        "Normalized dissimilarity [0, 1]"
        if value_column == "norm01"
        else "Raw metric value"
    )
    ax.set_xlabel(x_axis)
    ax.set_ylabel(y_label)
    ax.set_title(full_title)
    ax.grid(True, alpha=base_style.grid_alpha)
    figure.tight_layout()
    return figure, ax


def plot_comparison_results(
    source: ComparisonSource,
    *,
    value_column: ValueColumn = "norm01",
    x_axis: str = "subsample_size",
    filters: Mapping[str, Any] | None = None,
    ax: Axes | None = None,
    style: PlotStyle | None = None,
    figsize: tuple[float, float] | None = None,
    marker: str | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot ``raw`` or ``norm01`` comparison values from a CSV path or DataFrame."""
    results = load_comparison_source(source)
    selected = filter_comparison_results(results, x_axis=x_axis, filters=filters)
    dimension_columns = [
        col
        for col in results.columns
        if col not in _RESERVED_NON_DIM_COLUMNS.union({x_axis})
    ]
    return _plot_from_dataframe(
        selected,
        dimension_columns,
        value_column=value_column,
        x_axis=x_axis,
        ax=ax,
        style=style,
        figsize=figsize,
        marker=marker,
        title=title,
    )


def plot_raw_and_norm01(
    source: ComparisonSource,
    *,
    x_axis: str = "subsample_size",
    filters: Mapping[str, Any] | None = None,
    style: PlotStyle | None = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Plot ``raw`` and ``norm01`` side-by-side from a CSV path or DataFrame."""
    results = load_comparison_source(source)
    selected = filter_comparison_results(results, x_axis=x_axis, filters=filters)
    dimension_columns = [
        col
        for col in results.columns
        if col not in _RESERVED_NON_DIM_COLUMNS.union({x_axis})
    ]

    base_style = style if style is not None else PlotStyle(figsize=(14.0, 5.5))
    fig, (ax_raw, ax_norm) = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(max(base_style.figsize[0], 12.0), base_style.figsize[1]),
    )
    _plot_from_dataframe(
        selected,
        dimension_columns,
        value_column="raw",
        x_axis=x_axis,
        ax=ax_raw,
        style=base_style,
        title=f"raw by {x_axis}",
    )
    _plot_from_dataframe(
        selected,
        dimension_columns,
        value_column="norm01",
        x_axis=x_axis,
        ax=ax_norm,
        style=base_style,
        title=f"norm01 by {x_axis}",
    )
    fig.tight_layout()
    return fig, (ax_raw, ax_norm)
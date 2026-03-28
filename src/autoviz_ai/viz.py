from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from autoviz_ai.types import ChartSpec, DatasetProfile


BUSINESS_METRIC_PRIORITY = ["Revenue", "Profit", "Cost", "Units_Sold", "Unit_Price"]
BUSINESS_DIMENSION_PRIORITY = ["Region", "Category", "Product", "Salesperson"]


def _title_key(name: str) -> str:
    return name.lower().replace(" ", "").replace("_", "")


def _metric_rank(column: str) -> tuple[int, str]:
    normalized = _title_key(column)
    for index, preferred in enumerate(BUSINESS_METRIC_PRIORITY):
        if _title_key(preferred) == normalized:
            return (index, column)
    return (len(BUSINESS_METRIC_PRIORITY), column)


def _dimension_rank(column: str) -> tuple[int, str]:
    normalized = _title_key(column)
    for index, preferred in enumerate(BUSINESS_DIMENSION_PRIORITY):
        if _title_key(preferred) == normalized:
            return (index, column)
    return (len(BUSINESS_DIMENSION_PRIORITY), column)


def _top_numeric_columns(profile: DatasetProfile, limit: int = 5) -> list[str]:
    return sorted(profile.numerical_columns, key=_metric_rank)[:limit]


def _top_categorical_columns(profile: DatasetProfile, limit: int = 4) -> list[str]:
    return sorted(profile.categorical_columns, key=_dimension_rank)[:limit]


def _display_label(name: str) -> str:
    return name.replace("_", " ").strip().title()


def _apply_figure_style(figure: go.Figure, *, x_title: str, y_title: str) -> go.Figure:
    figure.update_layout(
        title={"text": ""},
        xaxis_title=x_title,
        yaxis_title=y_title,
        margin={"t": 20, "l": 20, "r": 20, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        showlegend=False,
    )
    return figure


def _build_histogram_figure(series: pd.Series, x_label: str) -> go.Figure:
    clean = series.dropna().astype(float)
    bins = min(24, max(8, int(math.sqrt(len(clean)))))
    counts, bin_edges = np.histogram(clean, bins=bins)
    figure = go.Figure(
        data=[
            go.Bar(
                x=bin_edges[:-1].tolist(),
                y=counts.tolist(),
                width=np.diff(bin_edges).tolist(),
                marker_color="#1f77b4",
            )
        ]
    )
    _apply_figure_style(figure, x_title=x_label, y_title="count")
    figure.update_layout(bargap=0.05)
    return figure


def _build_bar_figure(
    *,
    x: list,
    y: list,
    x_title: str,
    y_title: str,
    orientation: str = "v",
    show_value_labels: bool = False,
) -> go.Figure:
    text_values = None
    text_position = None
    text_template = None
    if show_value_labels:
        text_values = x if orientation == "h" else y
        text_position = "outside"
        text_template = "%{text:,.0f}" if orientation == "h" else "%{text:,.0f}"
    figure = go.Figure(
        data=[
            go.Bar(
                x=x,
                y=y,
                orientation=orientation,
                marker_color="#1f77b4",
                text=text_values,
                textposition=text_position,
                texttemplate=text_template,
                cliponaxis=False,
            )
        ]
    )
    _apply_figure_style(figure, x_title=x_title, y_title=y_title)
    if orientation == "h":
        figure.update_layout(
            yaxis={"categoryorder": "total ascending"},
        )
    return figure


def _build_scatter_figure(frame: pd.DataFrame, x_column: str, y_column: str) -> go.Figure:
    figure = go.Figure(
        data=[
            go.Scatter(
                x=frame[x_column].tolist(),
                y=frame[y_column].tolist(),
                mode="markers",
                marker={"size": 7, "opacity": 0.55, "color": "#1f77b4"},
            )
        ]
    )
    _apply_figure_style(figure, x_title=_display_label(x_column), y_title=_display_label(y_column))
    return figure


def _build_box_figure(frame: pd.DataFrame, category_column: str, numeric_column: str) -> go.Figure:
    figure = go.Figure(
        data=[
            go.Box(
                x=frame[category_column].astype(str).tolist(),
                y=frame[numeric_column].astype(float).tolist(),
                boxpoints="outliers",
                marker_color="#1f77b4",
            )
        ]
    )
    _apply_figure_style(figure, x_title=_display_label(category_column), y_title=_display_label(numeric_column))
    return figure


def _build_line_figure(frame: pd.DataFrame, datetime_column: str, numeric_column: str) -> go.Figure:
    figure = go.Figure(
        data=[
            go.Scatter(
                x=frame[datetime_column].tolist(),
                y=frame[numeric_column].tolist(),
                mode="lines+markers",
                line={"color": "#1f77b4", "width": 2},
                marker={"size": 6},
            )
        ]
    )
    _apply_figure_style(figure, x_title=_display_label(datetime_column), y_title=_display_label(numeric_column))
    return figure


def _build_area_figure(frame: pd.DataFrame, datetime_column: str, numeric_column: str) -> go.Figure:
    figure = go.Figure(
        data=[
            go.Scatter(
                x=frame[datetime_column].tolist(),
                y=frame[numeric_column].tolist(),
                mode="lines",
                fill="tozeroy",
                line={"color": "#0b6aa2", "width": 2.5},
                fillcolor="rgba(31,119,180,0.24)",
            )
        ]
    )
    _apply_figure_style(figure, x_title=_display_label(datetime_column), y_title=_display_label(numeric_column))
    return figure


def _build_donut_figure(labels: list[str], values: list[float], metric: str) -> go.Figure:
    figure = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                sort=False,
                textinfo="label+percent",
                hovertemplate="%{label}: %{value:,.0f} (%{percent})<extra></extra>",
            )
        ]
    )
    figure.update_layout(
        title={"text": ""},
        margin={"t": 20, "l": 20, "r": 20, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        showlegend=True,
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.18, "x": 0},
    )
    return figure


def _build_treemap_figure(frame: pd.DataFrame, parent_column: str, child_column: str, metric: str) -> go.Figure:
    display_frame = frame.rename(
        columns={
            parent_column: _display_label(parent_column),
            child_column: _display_label(child_column),
        }
    )
    figure = px.treemap(
        display_frame,
        path=[_display_label(parent_column), _display_label(child_column)],
        values=metric,
    )
    figure.update_layout(
        title={"text": ""},
        margin={"t": 20, "l": 10, "r": 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=340,
    )
    figure.update_traces(textinfo="label+value")
    return figure


def _build_waterfall_figure(metric_totals: list[tuple[str, float]]) -> go.Figure:
    labels = [label for label, _ in metric_totals]
    values = [value for _, value in metric_totals]
    measures = ["absolute", "relative", "total"]
    figure = go.Figure(
        go.Waterfall(
            name="Contribution",
            orientation="v",
            measure=measures[: len(labels)],
            x=labels,
            textposition="outside",
            y=values,
            connector={"line": {"color": "rgba(31,119,180,0.45)"}},
        )
    )
    _apply_figure_style(figure, x_title="", y_title="Value")
    return figure


def _build_bubble_figure(frame: pd.DataFrame, x_column: str, y_column: str, size_column: str) -> go.Figure:
    size_series = frame[size_column].astype(float)
    max_size = max(size_series.max(), 1)
    scaled = (size_series / max_size) * 36 + 8
    figure = go.Figure(
        data=[
            go.Scatter(
                x=frame[x_column].tolist(),
                y=frame[y_column].tolist(),
                mode="markers",
                marker={
                    "size": scaled.tolist(),
                    "opacity": 0.5,
                    "color": "#1f77b4",
                    "line": {"width": 1, "color": "rgba(15,39,66,0.25)"},
                },
            )
        ]
    )
    _apply_figure_style(figure, x_title=_display_label(x_column), y_title=_display_label(y_column))
    return figure


def _figure_has_plottable_values(figure: go.Figure) -> bool:
    for trace in figure.data:
        for attribute in ("x", "y", "z", "values", "labels"):
            values = getattr(trace, attribute, None)
            if values is None:
                continue
            series = pd.Series(list(values)).dropna()
            if not series.empty:
                return True
    return False


def _append_chart_if_valid(charts: list[ChartSpec], chart: ChartSpec) -> None:
    if _figure_has_plottable_values(chart.figure):
        charts.append(chart)


def _has_meaningful_numeric_distribution(series: pd.Series, minimum_rows: int = 3) -> bool:
    clean = series.dropna()
    return len(clean) >= minimum_rows and clean.nunique(dropna=True) > 1


def _pick_scatter_pair(dataframe: pd.DataFrame, numeric_columns: list[str]) -> tuple[str, str] | None:
    preferred_pairs = [
        ("Units_Sold", "Unit_Price"),
        ("Revenue", "Profit"),
        ("Revenue", "Cost"),
        ("Unit_Price", "Profit"),
    ]
    available = set(numeric_columns)
    for left_column, right_column in preferred_pairs:
        if left_column in available and right_column in available:
            clean = dataframe[[left_column, right_column]].dropna()
            if len(clean) >= 3 and clean[left_column].nunique() > 1 and clean[right_column].nunique() > 1:
                return left_column, right_column

    for left_index, left_column in enumerate(numeric_columns):
        for right_column in numeric_columns[left_index + 1 :]:
            clean = dataframe[[left_column, right_column]].dropna()
            if len(clean) >= 3 and clean[left_column].nunique() > 1 and clean[right_column].nunique() > 1:
                return left_column, right_column
    return None


def _build_time_series_candidates(
    dataframe: pd.DataFrame,
    datetime_column: str,
    numeric_columns: list[str],
) -> list[ChartSpec]:
    charts: list[ChartSpec] = []
    first_metric = numeric_columns[0] if numeric_columns else None
    for metric in numeric_columns[:3]:
        frame = dataframe[[datetime_column, metric]].dropna().copy()
        if len(frame) < 3 or frame[metric].nunique(dropna=True) <= 1:
            continue
        frame[datetime_column] = pd.to_datetime(frame[datetime_column], errors="coerce")
        frame = frame.dropna().sort_values(datetime_column)
        if frame.empty:
            continue

        unique_dates = frame[datetime_column].dt.normalize().nunique()
        if unique_dates > 45:
            aggregated = (
                frame.assign(period=frame[datetime_column].dt.to_period("M").dt.to_timestamp())
                .groupby("period", as_index=False)[metric]
                .sum()
            )
            x_column = "period"
            title = f"Monthly {metric} trend"
            description = f"Shows how total {metric} changes month by month."
        else:
            aggregated = (
                frame.assign(period=frame[datetime_column].dt.normalize())
                .groupby("period", as_index=False)[metric]
                .sum()
            )
            x_column = "period"
            title = f"Daily {metric} trend"
            description = f"Shows how total {metric} changes day by day."

        if len(aggregated) < 3 or aggregated[metric].nunique(dropna=True) <= 1:
            continue
        figure = _build_line_figure(aggregated, x_column, metric)
        _append_chart_if_valid(
            charts,
            ChartSpec(
                chart_id=f"trend::{metric}",
                title=f"Monthly {_display_label(metric)} Trend" if unique_dates > 45 else f"Daily {_display_label(metric)} Trend",
                chart_type="line",
                figure=figure,
                description=f"Shows how total {_display_label(metric)} changes over time.",
            ),
        )
        if metric == first_metric:
            area_figure = _build_area_figure(aggregated, x_column, metric)
            _append_chart_if_valid(
                charts,
                ChartSpec(
                    chart_id=f"area::{metric}",
                    title=f"{_display_label(metric)} Momentum Area",
                    chart_type="area",
                    figure=area_figure,
                    description=f"Highlights the volume and direction of {_display_label(metric)} over time.",
                ),
            )
    return charts


def _build_category_metric_candidates(
    dataframe: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> list[ChartSpec]:
    charts: list[ChartSpec] = []
    for metric in numeric_columns[:3]:
        for dimension in categorical_columns[:3]:
            frame = dataframe[[dimension, metric]].dropna().copy()
            if len(frame) < 3:
                continue
            grouped = frame.groupby(dimension, as_index=False)[metric].sum().sort_values(metric, ascending=False)
            if grouped.empty or grouped[dimension].nunique(dropna=True) <= 1:
                continue

            if grouped.shape[0] > 10:
                grouped = grouped.head(10)
                orientation = "h"
                title = f"Top {_display_label(dimension)} by {_display_label(metric)}"
                description = f"Ranks the highest {_display_label(dimension)} groups by total {_display_label(metric)}."
                x_values = grouped[metric].tolist()
                y_values = grouped[dimension].astype(str).tolist()
                x_title = _display_label(metric)
                y_title = _display_label(dimension)
                chart_type = "horizontal_bar"
                show_value_labels = True
            else:
                orientation = "v"
                title = f"{_display_label(metric)} by {_display_label(dimension)}"
                description = f"Compares total {_display_label(metric)} across {_display_label(dimension)}."
                x_values = grouped[dimension].astype(str).tolist()
                y_values = grouped[metric].tolist()
                x_title = _display_label(dimension)
                y_title = _display_label(metric)
                chart_type = "bar"
                show_value_labels = grouped.shape[0] <= 6

            figure = _build_bar_figure(
                x=x_values,
                y=y_values,
                x_title=x_title,
                y_title=y_title,
                orientation=orientation,
                show_value_labels=show_value_labels,
            )
            _append_chart_if_valid(
                charts,
                ChartSpec(
                    chart_id=f"bar::{metric}::{dimension}",
                    title=title,
                    chart_type=chart_type,
                    figure=figure,
                    description=description,
                ),
            )
    return charts


def _build_share_candidates(
    dataframe: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> list[ChartSpec]:
    charts: list[ChartSpec] = []
    if not numeric_columns or not categorical_columns:
        return charts

    metric = numeric_columns[0]
    for dimension in categorical_columns[:2]:
        grouped = (
            dataframe[[dimension, metric]]
            .dropna()
            .groupby(dimension, as_index=False)[metric]
            .sum()
            .sort_values(metric, ascending=False)
        )
        if grouped.empty:
            continue
        unique_count = grouped[dimension].nunique(dropna=True)
        if 2 <= unique_count <= 6:
            figure = _build_donut_figure(
                grouped[dimension].astype(str).tolist(),
                grouped[metric].astype(float).tolist(),
                metric,
            )
            _append_chart_if_valid(
                charts,
                ChartSpec(
                    chart_id=f"share::{metric}::{dimension}",
                    title=f"{_display_label(metric)} Share by {_display_label(dimension)}",
                    chart_type="donut",
                    figure=figure,
                    description=f"Shows how total {_display_label(metric)} is split across {_display_label(dimension)}.",
                ),
            )
    return charts


def _build_hierarchy_candidate(
    dataframe: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> list[ChartSpec]:
    charts: list[ChartSpec] = []
    if len(numeric_columns) < 1 or len(categorical_columns) < 2:
        return charts

    metric = numeric_columns[0]
    parent_column, child_column = categorical_columns[:2]
    grouped = (
        dataframe[[parent_column, child_column, metric]]
        .dropna()
        .groupby([parent_column, child_column], as_index=False)[metric]
        .sum()
        .sort_values(metric, ascending=False)
        .head(12)
    )
    if (
        grouped.empty
        or grouped[parent_column].nunique(dropna=True) < 2
        or grouped[child_column].nunique(dropna=True) < 3
        or grouped[metric].astype(float).sum() <= 0
    ):
        return charts

    figure = _build_treemap_figure(grouped, parent_column, child_column, metric)
    _append_chart_if_valid(
        charts,
        ChartSpec(
            chart_id=f"treemap::{metric}::{parent_column}::{child_column}",
            title=f"{_display_label(metric)} Mix by {_display_label(parent_column)} and {_display_label(child_column)}",
            chart_type="treemap",
            figure=figure,
            description=f"Shows how {_display_label(metric)} is distributed across {_display_label(parent_column)} and {_display_label(child_column)} together.",
        ),
    )
    return charts


def _build_bridge_candidate(dataframe: pd.DataFrame) -> list[ChartSpec]:
    charts: list[ChartSpec] = []
    required_columns = ["Revenue", "Cost", "Profit"]
    if not all(column in dataframe.columns for column in required_columns):
        return charts

    revenue_total = float(pd.to_numeric(dataframe["Revenue"], errors="coerce").dropna().sum())
    cost_total = float(pd.to_numeric(dataframe["Cost"], errors="coerce").dropna().sum())
    profit_total = float(pd.to_numeric(dataframe["Profit"], errors="coerce").dropna().sum())
    if revenue_total == 0 and cost_total == 0 and profit_total == 0:
        return charts

    figure = _build_waterfall_figure(
        [
            ("Revenue", revenue_total),
            ("Cost", -cost_total),
            ("Profit", profit_total),
        ]
    )
    _append_chart_if_valid(
        charts,
        ChartSpec(
            chart_id="waterfall::profit-bridge",
            title="Revenue to Profit Bridge",
            chart_type="waterfall",
            figure=figure,
            description="Shows how cost converts gross revenue into realized profit.",
        ),
    )
    return charts


def _build_bubble_candidate(dataframe: pd.DataFrame, numeric_columns: list[str]) -> list[ChartSpec]:
    charts: list[ChartSpec] = []
    if len(numeric_columns) < 3:
        return charts

    preferred_triplets = [
        ("Revenue", "Profit", "Units_Sold"),
        ("Revenue", "Cost", "Profit"),
    ]
    available = set(numeric_columns)
    triplet: tuple[str, str, str] | None = None
    for candidate in preferred_triplets:
        if all(column in available for column in candidate):
            triplet = candidate
            break
    if triplet is None:
        triplet = tuple(numeric_columns[:3])  # type: ignore[assignment]

    x_column, y_column, size_column = triplet
    frame = dataframe[[x_column, y_column, size_column]].dropna()
    if len(frame) < 4 or frame[x_column].nunique() <= 1 or frame[y_column].nunique() <= 1:
        return charts

    figure = _build_bubble_figure(frame, x_column, y_column, size_column)
    _append_chart_if_valid(
        charts,
        ChartSpec(
            chart_id=f"bubble::{x_column}::{y_column}::{size_column}",
            title=f"{_display_label(y_column)} vs {_display_label(x_column)} Sized by {_display_label(size_column)}",
            chart_type="bubble",
            figure=figure,
            description=f"Shows the relationship between {_display_label(x_column)} and {_display_label(y_column)} with {_display_label(size_column)} as volume.",
        ),
    )
    return charts


def build_charts(dataframe: pd.DataFrame, profile: DatasetProfile) -> list[ChartSpec]:
    charts: list[ChartSpec] = []
    numeric_columns = [column for column in _top_numeric_columns(profile) if column in dataframe.columns]
    categorical_columns = [column for column in _top_categorical_columns(profile) if column in dataframe.columns]
    datetime_columns = [column for column in profile.datetime_columns if column in dataframe.columns]

    for column in numeric_columns:
        if not _has_meaningful_numeric_distribution(dataframe[column]):
            continue
        figure = _build_histogram_figure(dataframe[column], _display_label(column))
        _append_chart_if_valid(
            charts,
            ChartSpec(
                chart_id=f"hist::{column}",
                title=f"Distribution of {_display_label(column)}",
                chart_type="histogram",
                figure=figure,
                description=f"Shows the spread and concentration of values for {_display_label(column)}.",
            ),
        )

    for column in categorical_columns:
        counts = dataframe[column].astype("string").fillna("<missing>").value_counts().reset_index()
        counts.columns = [column, "count"]
        if counts.empty or counts[column].nunique(dropna=True) <= 1:
            continue
        if len(counts) > 12:
            counts = counts.head(12)
            figure = _build_bar_figure(
                x=counts["count"].tolist(),
                y=counts[column].astype(str).tolist(),
                x_title="count",
                y_title=_display_label(column),
                orientation="h",
                show_value_labels=True,
            )
            chart_type = "horizontal_bar"
            description = f"Shows how many records fall into each {_display_label(column)} group."
        else:
            figure = _build_bar_figure(
                x=counts[column].astype(str).tolist(),
                y=counts["count"].tolist(),
                x_title=_display_label(column),
                y_title="count",
                show_value_labels=len(counts) <= 6,
            )
            chart_type = "bar"
            description = f"Shows how records are distributed across {_display_label(column)}."
        _append_chart_if_valid(
            charts,
            ChartSpec(
                chart_id=f"count::{column}",
                title=f"Record Count by {_display_label(column)}",
                chart_type=chart_type,
                figure=figure,
                description=description,
            ),
        )

    if datetime_columns and numeric_columns:
        charts.extend(_build_time_series_candidates(dataframe, datetime_columns[0], numeric_columns))

    if numeric_columns and categorical_columns:
        charts.extend(_build_category_metric_candidates(dataframe, numeric_columns, categorical_columns))
        charts.extend(_build_share_candidates(dataframe, numeric_columns, categorical_columns))
        charts.extend(_build_hierarchy_candidate(dataframe, numeric_columns, categorical_columns))

    scatter_pair = _pick_scatter_pair(dataframe, numeric_columns)
    if scatter_pair:
        left_column, right_column = scatter_pair
        scatter_frame = dataframe[[left_column, right_column]].dropna()
        figure = _build_scatter_figure(
            scatter_frame,
            left_column,
            right_column,
        )
        _append_chart_if_valid(
            charts,
            ChartSpec(
                chart_id=f"scatter::{left_column}::{right_column}",
                title=f"{_display_label(left_column)} vs {_display_label(right_column)}",
                chart_type="scatter",
                figure=figure,
                description=f"Shows how {_display_label(left_column)} and {_display_label(right_column)} move together across records.",
            ),
        )

    if numeric_columns and categorical_columns:
        numeric_column = numeric_columns[0]
        categorical_column = categorical_columns[0]
        box_frame = dataframe[[categorical_column, numeric_column]].dropna()
        if len(box_frame) >= 3 and box_frame[numeric_column].nunique(dropna=True) > 1:
            figure = _build_box_figure(
                box_frame,
                categorical_column,
                numeric_column,
            )
            _append_chart_if_valid(
                charts,
                ChartSpec(
                    chart_id=f"box::{numeric_column}::{categorical_column}",
                    title=f"{_display_label(numeric_column)} by {_display_label(categorical_column)}",
                    chart_type="box",
                    figure=figure,
                    description=f"Shows the spread of {_display_label(numeric_column)} inside each {_display_label(categorical_column)} group.",
                ),
            )

    charts.extend(_build_bridge_candidate(dataframe))
    charts.extend(_build_bubble_candidate(dataframe, numeric_columns))

    if len(numeric_columns) >= 3:
        eligible_columns = [
            column for column in numeric_columns if _has_meaningful_numeric_distribution(dataframe[column], minimum_rows=3)
        ]
        if len(eligible_columns) >= 3:
            correlation = dataframe[eligible_columns].corr(numeric_only=True)
            finite_corr = correlation.where(~correlation.isna())
            off_diagonal = finite_corr.where(~np.eye(len(finite_corr), dtype=bool))
            if not off_diagonal.dropna(how="all").dropna(axis=1, how="all").empty:
                figure = go.Figure(
                    data=go.Heatmap(
                        z=correlation.values.tolist(),
                        x=correlation.columns.tolist(),
                        y=correlation.index.tolist(),
                        colorscale="Blues",
                        zmin=-1,
                        zmax=1,
                        colorbar={"title": "Correlation"},
                    )
                )
                _apply_figure_style(figure, x_title="", y_title="")
                _append_chart_if_valid(
                    charts,
                    ChartSpec(
                        chart_id="heatmap::correlation",
                        title="Correlation Heatmap",
                        chart_type="heatmap",
                        figure=figure,
                        description="Shows which numeric metrics are moving together most strongly.",
                    ),
                )

    unique_charts: list[ChartSpec] = []
    seen_ids: set[str] = set()
    for chart in charts:
        if chart.chart_id in seen_ids:
            continue
        seen_ids.add(chart.chart_id)
        unique_charts.append(chart)
    return unique_charts

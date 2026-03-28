from __future__ import annotations

import pandas as pd

from autoviz_ai.profiler import build_dataset_profile
from autoviz_ai.viz import build_charts


def test_visualization_rules_generate_expected_chart_types() -> None:
    dataframe = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
            "sales": [100, 120, 130],
            "profit": [10, 12, 15],
            "cost": [90, 108, 115],
            "region": ["North", "South", "North"],
        }
    )
    profile = build_dataset_profile(dataframe, "metrics.csv")
    charts = build_charts(dataframe, profile)
    chart_types = {chart.chart_type for chart in charts}
    assert {"histogram", "bar", "scatter", "box", "line", "heatmap"} <= chart_types


def test_visualization_generates_executive_chart_variants() -> None:
    dataframe = pd.DataFrame(
        {
            "Date": pd.date_range("2026-01-01", periods=24, freq="MS"),
            "Revenue": [1000 + index * 60 for index in range(24)],
            "Cost": [700 + index * 40 for index in range(24)],
            "Profit": [300 + index * 20 for index in range(24)],
            "Units_Sold": [50 + (index % 6) * 5 for index in range(24)],
            "Region": ["North", "South", "East", "West"] * 6,
            "Category": ["A", "B", "C", "A"] * 6,
        }
    )
    profile = build_dataset_profile(dataframe, "executive.csv")
    charts = build_charts(dataframe, profile)
    chart_types = {chart.chart_type for chart in charts}
    assert {"area", "donut", "treemap", "waterfall", "bubble"} <= chart_types

    for chart in charts:
        if hasattr(chart.figure.layout, "title"):
            assert chart.figure.layout.title.text == ""


def test_visualization_gracefully_handles_no_chart_case() -> None:
    dataframe = pd.DataFrame({"flag": [True, False, True]})
    profile = build_dataset_profile(dataframe, "flags.csv")
    charts = build_charts(dataframe, profile)
    assert charts


def test_visualization_skips_empty_or_degenerate_plots() -> None:
    dataframe = pd.DataFrame(
        {
            "date": [pd.NaT, pd.NaT, pd.Timestamp("2026-01-03")],
            "sales": [None, None, 10],
            "profit": [None, None, 10],
            "constant": [5, 5, 5],
            "region": [None, None, "North"],
        }
    )
    profile = build_dataset_profile(dataframe, "sparse.csv")
    charts = build_charts(dataframe, profile)
    chart_types = {chart.chart_type for chart in charts}
    assert "scatter" not in chart_types
    assert "line" not in chart_types
    assert "heatmap" not in chart_types


def test_visualization_skips_constant_numeric_distributions() -> None:
    dataframe = pd.DataFrame(
        {
            "revenue": [100, 100, 100, 100],
            "cost": [50, 50, 50, 50],
            "profit": [50, 50, 50, 50],
            "unitprice": [10, 10, 10, 10],
            "unitsold": [5, 5, 5, 5],
            "region": ["North", "North", "North", "North"],
        }
    )
    profile = build_dataset_profile(dataframe, "constant_metrics.csv")
    charts = build_charts(dataframe, profile)
    titles = {chart.title.lower() for chart in charts}
    assert "distribution of profit" not in titles
    assert "distribution of revenue" not in titles
    assert "distribution of cost" not in titles
    assert "unitprice vs unitsold" not in titles
    assert "correlation heatmap" not in titles


def test_horizontal_count_chart_uses_category_axis_and_clear_title() -> None:
    dataframe = pd.DataFrame(
        {
            "region": [f"Region {index}" for index in range(15)],
            "revenue": list(range(100, 115)),
            "profit": list(range(10, 25)),
            "cost": list(range(90, 105)),
        }
    )
    profile = build_dataset_profile(dataframe, "regions.csv")
    charts = build_charts(dataframe, profile)
    count_chart = next(chart for chart in charts if chart.chart_id == "count::region")
    assert count_chart.title == "Record Count by Region"

from __future__ import annotations

import pandas as pd

from autoviz_ai.chart_guidance import recommend_charts
from autoviz_ai.profiler import build_dataset_profile
from autoviz_ai.viz import build_charts


def test_chart_guidance_limits_dashboard_charts_and_prefers_business_views() -> None:
    dataframe = pd.DataFrame(
        {
            "Date": pd.date_range("2026-01-01", periods=60, freq="D"),
            "Region": ["North", "South", "East", "West", "North"] * 12,
            "Category": ["A", "B", "A", "B", "C"] * 12,
            "Units_Sold": list(range(1, 61)),
            "Unit_Price": [100 + (index % 10) * 20 for index in range(60)],
            "Revenue": [1000 + index * 50 for index in range(60)],
            "Cost": [700 + index * 35 for index in range(60)],
            "Profit": [300 + index * 15 for index in range(60)],
        }
    )
    profile = build_dataset_profile(dataframe, "dashboard.csv")
    charts = build_charts(dataframe, profile)
    recommended = recommend_charts(
        profile,
        charts,
        provider="fallback",
        openai_api_key=None,
        openai_model="gpt-4o-mini",
        euri_api_key=None,
        euri_model="gpt-4.1-nano",
        limit=6,
    )
    assert len(recommended) <= 6
    titles = [chart.title for chart in recommended]
    assert any("Revenue" in title or "Profit" in title for title in titles)
    assert all(chart.rationale for chart in recommended)

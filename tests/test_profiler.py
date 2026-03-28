from __future__ import annotations

import pandas as pd

from autoviz_ai.profiler import build_dataset_profile


def test_profile_detects_core_metadata_and_types() -> None:
    dataframe = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-02"],
            "sales": [100, 120, 120],
            "region": ["North", "South", "South"],
        }
    )
    profile = build_dataset_profile(dataframe, "sales.csv")
    assert profile.metadata.row_count == 3
    assert "sales" in profile.numerical_columns
    assert "region" in profile.categorical_columns
    assert "date" in profile.datetime_columns
    assert isinstance(profile.quality_issues, list)
    assert isinstance(profile.cleaning_recommendations, list)
    assert isinstance(profile.business_highlights, list)


def test_profile_reports_missing_values_and_duplicates() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["A", "A", "A"],
            "value": [1, 1, None],
        }
    )
    profile = build_dataset_profile(dataframe, "dupes.csv")
    assert profile.metadata.duplicate_rows == 1
    assert profile.missing_values[0].column == "value"
    assert profile.missing_values[0].missing_count == 1


def test_profile_handles_high_cardinality_categorical() -> None:
    dataframe = pd.DataFrame(
        {
            "name": [f"item_{index}" for index in range(20)],
            "score": list(range(20)),
        }
    )
    profile = build_dataset_profile(dataframe, "high_cardinality.csv")
    category = next(item for item in profile.categorical_profiles if item.column == "name")
    assert category.unique_count == 20


def test_profile_recommends_cleaning_for_missing_duplicates_and_outliers() -> None:
    dataframe = pd.DataFrame(
        {
            "region": ["North", "north ", None, "North"],
            "sales": [10, 12, None, 500],
        }
    )
    dataframe = pd.concat([dataframe, dataframe.iloc[[0]]], ignore_index=True)
    profile = build_dataset_profile(dataframe, "quality.csv")
    strategies = {item.strategy for item in profile.cleaning_recommendations}
    assert "drop_duplicates" in strategies
    assert "fill_numeric_median" in strategies
    assert "fill_categorical_mode" in strategies


def test_profile_detects_numeric_and_datetime_text_candidates() -> None:
    dataframe = pd.DataFrame(
        {
            "amount": ["1,200", "950", "oops", "1050"],
            "ordered_at": ["2026-01-01", "01/02/2026", "bad-date", "2026/01/04"],
            "region": ["North", "South", "East", "West"],
        }
    )
    profile = build_dataset_profile(dataframe, "coercion.csv")
    strategies = {item.strategy: item.column for item in profile.cleaning_recommendations}
    assert any(item.strategy == "convert_numeric_text" and item.column == "amount" for item in profile.cleaning_recommendations)
    assert any(item.strategy == "convert_datetime_text" and item.column == "ordered_at" for item in profile.cleaning_recommendations)

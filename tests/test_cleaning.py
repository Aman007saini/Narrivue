from __future__ import annotations

import pandas as pd

from autoviz_ai.cleaning import apply_cleaning_actions
from autoviz_ai.profiler import build_dataset_profile


def test_cleaning_actions_apply_recommended_changes() -> None:
    dataframe = pd.DataFrame(
        {
            "category": [" A", "a", None, "A"],
            "value": [1, 2, None, 200],
        }
    )
    dataframe = pd.concat([dataframe, dataframe.iloc[[0]]], ignore_index=True)
    profile = build_dataset_profile(dataframe, "dirty.csv")
    selected = [
        action.action_id
        for action in profile.cleaning_recommendations
        if action.strategy in {"drop_duplicates", "fill_numeric_median", "fill_categorical_mode", "normalize_categories"}
    ]
    cleaned, summaries = apply_cleaning_actions(dataframe, profile.cleaning_recommendations, selected)
    assert cleaned.duplicated().sum() == 0
    assert cleaned["value"].isna().sum() == 0
    assert cleaned["category"].isna().sum() == 0
    assert "A" in set(cleaned["category"])
    assert summaries


def test_cleaning_converts_text_columns_to_numeric_and_datetime() -> None:
    dataframe = pd.DataFrame(
        {
            "amount": ["1,200", "950", "oops", None],
            "ordered_at": ["2026-01-01", "01/02/2026", "bad-date", None],
            "region": ["North", "South", "East", "West"],
        }
    )
    profile = build_dataset_profile(dataframe, "typedirty.csv")
    selected = [
        action.action_id
        for action in profile.cleaning_recommendations
        if action.strategy in {"convert_numeric_text", "convert_datetime_text"}
    ]
    cleaned, summaries = apply_cleaning_actions(dataframe, profile.cleaning_recommendations, selected)
    assert str(cleaned["amount"].dtype).startswith(("float", "Int", "int"))
    assert "datetime64" in str(cleaned["ordered_at"].dtype)
    assert summaries

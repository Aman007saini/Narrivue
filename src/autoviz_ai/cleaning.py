from __future__ import annotations

from io import BytesIO

import pandas as pd

from autoviz_ai.types import CleaningRecommendation


def _coerce_numeric_like_series(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "null": pd.NA})
    return pd.to_numeric(cleaned, errors="coerce")


def _fill_numeric_median(dataframe: pd.DataFrame, column: str) -> str:
    median_value = dataframe[column].median()
    dataframe[column] = dataframe[column].fillna(median_value)
    return f"Filled missing values in {column} with median {median_value}."


def _fill_categorical_mode(dataframe: pd.DataFrame, column: str) -> str:
    mode_series = dataframe[column].mode(dropna=True)
    fill_value = mode_series.iloc[0] if not mode_series.empty else "Unknown"
    dataframe[column] = dataframe[column].fillna(fill_value)
    return f"Filled missing values in {column} with '{fill_value}'."


def _cap_outliers(dataframe: pd.DataFrame, column: str) -> str:
    series = dataframe[column]
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    dataframe[column] = series.clip(lower=lower_bound, upper=upper_bound)
    return f"Capped outliers in {column} to the range [{lower_bound}, {upper_bound}]."


def _normalize_categories(dataframe: pd.DataFrame, column: str) -> str:
    series = dataframe[column].astype("string")
    dataframe[column] = series.str.strip().str.title()
    return f"Normalized whitespace and capitalization in {column}."


def _drop_constant(dataframe: pd.DataFrame, column: str) -> str:
    dataframe.drop(columns=[column], inplace=True, errors="ignore")
    return f"Dropped constant column {column}."


def _convert_numeric_text(dataframe: pd.DataFrame, column: str) -> str:
    converted = _coerce_numeric_like_series(dataframe[column])
    converted_count = int(converted.notna().sum())
    dataframe[column] = converted
    return f"Converted {column} to numeric with {converted_count} successfully parsed values."


def _convert_datetime_text(dataframe: pd.DataFrame, column: str) -> str:
    converted = pd.to_datetime(dataframe[column], errors="coerce", utc=False, format="mixed")
    converted_count = int(converted.notna().sum())
    dataframe[column] = converted
    return f"Converted {column} to datetime with {converted_count} successfully parsed values."


def apply_cleaning_actions(
    dataframe: pd.DataFrame,
    actions: list[CleaningRecommendation],
    selected_action_ids: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    cleaned = dataframe.copy()
    summaries: list[str] = []
    action_lookup = {action.action_id: action for action in actions}
    value_transform_applied = False

    for action_id in selected_action_ids:
        action = action_lookup.get(action_id)
        if action is None:
            continue
        if action.strategy == "drop_duplicates":
            removed_count = int(cleaned.duplicated().sum())
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            summaries.append(f"Dropped {removed_count} duplicate rows.")
        elif action.strategy == "fill_numeric_median" and action.column in cleaned.columns:
            summaries.append(_fill_numeric_median(cleaned, action.column))
            value_transform_applied = True
        elif action.strategy == "fill_categorical_mode" and action.column in cleaned.columns:
            summaries.append(_fill_categorical_mode(cleaned, action.column))
            value_transform_applied = True
        elif action.strategy == "cap_outliers" and action.column in cleaned.columns:
            summaries.append(_cap_outliers(cleaned, action.column))
            value_transform_applied = True
        elif action.strategy == "normalize_categories" and action.column in cleaned.columns:
            summaries.append(_normalize_categories(cleaned, action.column))
            value_transform_applied = True
        elif action.strategy == "drop_constant" and action.column in cleaned.columns:
            summaries.append(_drop_constant(cleaned, action.column))
        elif action.strategy == "convert_numeric_text" and action.column in cleaned.columns:
            summaries.append(_convert_numeric_text(cleaned, action.column))
            value_transform_applied = True
        elif action.strategy == "convert_datetime_text" and action.column in cleaned.columns:
            summaries.append(_convert_datetime_text(cleaned, action.column))
            value_transform_applied = True

    if value_transform_applied:
        removed_count = int(cleaned.duplicated().sum())
        if removed_count > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            summaries.append(
                f"Removed {removed_count} additional duplicate rows created after normalization or imputation."
            )

    return cleaned, summaries


def dataframe_to_csv_bytes(dataframe: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    dataframe.to_csv(buffer, index=False)
    return buffer.getvalue()

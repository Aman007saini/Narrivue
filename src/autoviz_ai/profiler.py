from __future__ import annotations

from math import isnan

import pandas as pd

from autoviz_ai.types import (
    CategoricalColumnProfile,
    CleaningRecommendation,
    CorrelationSummary,
    DataQualityIssue,
    DatasetMetadata,
    DatasetProfile,
    MissingValueSummary,
    NumericColumnProfile,
)


def _classify_columns(dataframe: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numerical_columns: list[str] = []
    categorical_columns: list[str] = []
    datetime_columns: list[str] = []

    for column in dataframe.columns:
        series = dataframe[column]
        if pd.api.types.is_bool_dtype(series):
            categorical_columns.append(column)
            continue
        if pd.api.types.is_numeric_dtype(series):
            numerical_columns.append(column)
            continue
        if pd.api.types.is_datetime64_any_dtype(series):
            datetime_columns.append(column)
            continue

        converted = _coerce_datetime_like_series(series)
        non_null_ratio = converted.notna().mean() if len(series) else 0.0
        if non_null_ratio >= 0.8 and converted.notna().sum() >= 2:
            dataframe[column] = converted
            datetime_columns.append(column)
        else:
            categorical_columns.append(column)

    return numerical_columns, categorical_columns, datetime_columns


def _safe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        cast_value = float(value)
    except (TypeError, ValueError):
        return None
    if isnan(cast_value):
        return None
    return cast_value


def _build_numeric_profiles(dataframe: pd.DataFrame, numerical_columns: list[str]) -> list[NumericColumnProfile]:
    profiles: list[NumericColumnProfile] = []
    for column in numerical_columns:
        series = dataframe[column].dropna()
        if series.empty:
            profiles.append(
                NumericColumnProfile(
                    column=column,
                    count=0,
                    mean=None,
                    median=None,
                    std=None,
                    min=None,
                    max=None,
                    q1=None,
                    q3=None,
                    iqr=None,
                    outlier_count=0,
                )
            )
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = series[(series < lower_bound) | (series > upper_bound)]
        profiles.append(
            NumericColumnProfile(
                column=column,
                count=int(series.count()),
                mean=_safe_float(series.mean()),
                median=_safe_float(series.median()),
                std=_safe_float(series.std()),
                min=_safe_float(series.min()),
                max=_safe_float(series.max()),
                q1=_safe_float(q1),
                q3=_safe_float(q3),
                iqr=_safe_float(iqr),
                outlier_count=int(outliers.count()),
            )
        )
    return profiles


def _build_categorical_profiles(
    dataframe: pd.DataFrame, categorical_columns: list[str]
) -> list[CategoricalColumnProfile]:
    profiles: list[CategoricalColumnProfile] = []
    for column in categorical_columns:
        value_counts = dataframe[column].astype("string").fillna("<missing>").value_counts()
        top_values = [(str(index), int(count)) for index, count in value_counts.head(10).items()]
        profiles.append(
            CategoricalColumnProfile(
                column=column,
                unique_count=int(dataframe[column].nunique(dropna=True)),
                top_values=top_values,
            )
        )
    return profiles


def _build_missing_values(dataframe: pd.DataFrame) -> list[MissingValueSummary]:
    missing_values: list[MissingValueSummary] = []
    row_count = max(len(dataframe), 1)
    for column in dataframe.columns:
        missing_count = int(dataframe[column].isna().sum())
        missing_values.append(
            MissingValueSummary(
                column=column,
                missing_count=missing_count,
                missing_percentage=round((missing_count / row_count) * 100, 2),
            )
        )
    return sorted(missing_values, key=lambda item: item.missing_count, reverse=True)


def _build_correlation_summary(
    dataframe: pd.DataFrame, numerical_columns: list[str]
) -> list[CorrelationSummary]:
    if len(numerical_columns) < 2:
        return []

    correlation_matrix = dataframe[numerical_columns].corr(numeric_only=True)
    pairs: list[CorrelationSummary] = []
    for left_index, left_column in enumerate(numerical_columns):
        for right_column in numerical_columns[left_index + 1 :]:
            coefficient = correlation_matrix.loc[left_column, right_column]
            if pd.isna(coefficient):
                continue
            pairs.append(
                CorrelationSummary(
                    pair=f"{left_column} vs {right_column}",
                    coefficient=round(float(coefficient), 3),
                )
            )
    return sorted(pairs, key=lambda item: abs(item.coefficient), reverse=True)[:5]


def _find_column(columns: list[str], preferred_names: list[str]) -> str | None:
    normalized_map = {_normalize_column_name(column): column for column in columns}
    for preferred in preferred_names:
        match = normalized_map.get(_normalize_column_name(preferred))
        if match:
            return match
    return None


def _normalize_column_name(name: str) -> str:
    return name.lower().replace(" ", "").replace("_", "")


def _build_business_highlights(
    dataframe: pd.DataFrame,
    numerical_columns: list[str],
    categorical_columns: list[str],
    datetime_columns: list[str],
) -> list[str]:
    highlights: list[str] = []

    revenue_column = _find_column(numerical_columns, ["Revenue", "Sales"])
    profit_column = _find_column(numerical_columns, ["Profit"])
    cost_column = _find_column(numerical_columns, ["Cost"])
    units_column = _find_column(numerical_columns, ["Units_Sold", "Quantity", "Units"])
    date_column = datetime_columns[0] if datetime_columns else None
    top_dimension = _find_column(categorical_columns, ["Region", "Category", "Product"])

    if revenue_column and dataframe[revenue_column].dropna().any():
        total_revenue = float(dataframe[revenue_column].fillna(0).sum())
        highlights.append(f"Total {revenue_column} across the dataset is {total_revenue:,.2f}.")

    if profit_column and dataframe[profit_column].dropna().any():
        total_profit = float(dataframe[profit_column].fillna(0).sum())
        highlights.append(f"Total {profit_column} is {total_profit:,.2f}.")

    if revenue_column and profit_column:
        revenue_total = float(dataframe[revenue_column].fillna(0).sum())
        profit_total = float(dataframe[profit_column].fillna(0).sum())
        if revenue_total:
            margin = (profit_total / revenue_total) * 100
            highlights.append(f"Overall profit margin is approximately {margin:.2f}% based on total revenue and profit.")

    if revenue_column and top_dimension:
        grouped = (
            dataframe[[top_dimension, revenue_column]]
            .dropna()
            .groupby(top_dimension, as_index=False)[revenue_column]
            .sum()
            .sort_values(revenue_column, ascending=False)
        )
        if not grouped.empty:
            top_row = grouped.iloc[0]
            highlights.append(
                f"{top_row[top_dimension]} is the leading {top_dimension} by {revenue_column}, contributing {float(top_row[revenue_column]):,.2f}."
            )

    if date_column and revenue_column:
        trend_frame = (
            dataframe[[date_column, revenue_column]]
            .dropna()
            .assign(period=lambda frame: pd.to_datetime(frame[date_column]).dt.to_period("M").dt.to_timestamp())
            .groupby("period", as_index=False)[revenue_column]
            .sum()
            .sort_values("period")
        )
        if len(trend_frame) >= 2:
            first_value = float(trend_frame.iloc[0][revenue_column])
            last_value = float(trend_frame.iloc[-1][revenue_column])
            if first_value:
                change_pct = ((last_value - first_value) / first_value) * 100
                direction = "increased" if change_pct >= 0 else "declined"
                highlights.append(
                    f"Monthly {revenue_column} has {direction} by {abs(change_pct):.2f}% from the first observed month to the latest one."
                )

    if units_column and revenue_column:
        units_total = float(dataframe[units_column].fillna(0).sum())
        revenue_total = float(dataframe[revenue_column].fillna(0).sum())
        if units_total:
            avg_revenue_per_unit = revenue_total / units_total
            highlights.append(
                f"Average realized {revenue_column} per unit is approximately {avg_revenue_per_unit:,.2f}."
            )

    if cost_column and revenue_column:
        cost_total = float(dataframe[cost_column].fillna(0).sum())
        revenue_total = float(dataframe[revenue_column].fillna(0).sum())
        if revenue_total:
            cost_ratio = (cost_total / revenue_total) * 100
            highlights.append(f"Cost base is running at roughly {cost_ratio:.2f}% of revenue.")

    return highlights[:6]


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


def _coerce_datetime_like_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=False, format="mixed")


def _conversion_candidates(
    dataframe: pd.DataFrame,
    categorical_columns: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    numeric_like: dict[str, float] = {}
    datetime_like: dict[str, float] = {}

    for column in categorical_columns:
        series = dataframe[column]
        non_null = series.dropna()
        if len(non_null) < 3:
            continue

        numeric_converted = _coerce_numeric_like_series(series)
        numeric_ratio = numeric_converted.notna().sum() / max(len(non_null), 1)
        if 0.6 <= numeric_ratio < 0.98:
            numeric_like[column] = round(float(numeric_ratio), 2)

        datetime_converted = _coerce_datetime_like_series(series)
        datetime_ratio = datetime_converted.notna().sum() / max(len(non_null), 1)
        if 0.5 <= datetime_ratio < 0.98:
            datetime_like[column] = round(float(datetime_ratio), 2)

    return numeric_like, datetime_like


def _build_quality_issues(
    metadata: DatasetMetadata,
    missing_values: list[MissingValueSummary],
    numeric_profiles: list[NumericColumnProfile],
    categorical_profiles: list[CategoricalColumnProfile],
    numeric_like_columns: dict[str, float],
    datetime_like_columns: dict[str, float],
) -> tuple[list[DataQualityIssue], list[str]]:
    issues: list[DataQualityIssue] = []
    constant_columns: list[str] = []

    if metadata.duplicate_rows > 0:
        issues.append(
            DataQualityIssue(
                severity="high",
                title="Duplicate rows detected",
                description=f"{metadata.duplicate_rows} duplicate rows may distort profiling and trends.",
            )
        )

    for item in missing_values:
        if item.missing_percentage >= 30:
            issues.append(
                DataQualityIssue(
                    severity="high",
                    title="High missingness",
                    description=f"{item.column} is missing {item.missing_percentage}% of values.",
                    column=item.column,
                )
            )
        elif item.missing_percentage >= 10:
            issues.append(
                DataQualityIssue(
                    severity="medium",
                    title="Moderate missingness",
                    description=f"{item.column} is missing {item.missing_percentage}% of values.",
                    column=item.column,
                )
            )

    for item in numeric_profiles:
        if item.outlier_count > 0 and item.count > 0:
            outlier_ratio = item.outlier_count / max(item.count, 1)
            if outlier_ratio >= 0.1:
                issues.append(
                    DataQualityIssue(
                        severity="medium",
                        title="Potential outlier cluster",
                        description=f"{item.column} has {item.outlier_count} outliers ({outlier_ratio:.0%} of non-null values).",
                        column=item.column,
                    )
                )

    for item in categorical_profiles:
        if item.unique_count <= 1:
            constant_columns.append(item.column)
            issues.append(
                DataQualityIssue(
                    severity="low",
                    title="Constant column",
                    description=f"{item.column} contains only one distinct value and may add no analytical value.",
                    column=item.column,
                )
            )
            continue

        normalized_values = {value.strip().lower() for value, _ in item.top_values if value != "<missing>"}
        if len(normalized_values) < len([value for value, _ in item.top_values if value != "<missing>"]):
            issues.append(
                DataQualityIssue(
                    severity="low",
                    title="Inconsistent category labels",
                    description=f"{item.column} appears to contain categories that differ only by case or whitespace.",
                    column=item.column,
                )
            )

    for column, ratio in numeric_like_columns.items():
        issues.append(
            DataQualityIssue(
                severity="medium",
                title="Numeric values stored as text",
                description=f"{column} appears {ratio:.0%} parseable as numeric but is currently treated as categorical text.",
                column=column,
            )
        )

    for column, ratio in datetime_like_columns.items():
        issues.append(
            DataQualityIssue(
                severity="medium",
                title="Date values stored as text",
                description=f"{column} appears {ratio:.0%} parseable as datetime but includes inconsistent or invalid entries.",
                column=column,
            )
        )

    for item in numeric_profiles:
        if item.count <= 1:
            constant_columns.append(item.column)
            issues.append(
                DataQualityIssue(
                    severity="low",
                    title="Constant numeric column",
                    description=f"{item.column} has too few distinct values to contribute meaningful variation.",
                    column=item.column,
                )
            )

    deduped_constant_columns = sorted(set(constant_columns))
    return issues, deduped_constant_columns


def _build_cleaning_recommendations(
    metadata: DatasetMetadata,
    missing_values: list[MissingValueSummary],
    numeric_profiles: list[NumericColumnProfile],
    categorical_profiles: list[CategoricalColumnProfile],
    constant_columns: list[str],
    numeric_like_columns: dict[str, float],
    datetime_like_columns: dict[str, float],
) -> list[CleaningRecommendation]:
    recommendations: list[CleaningRecommendation] = []

    if metadata.duplicate_rows > 0:
        recommendations.append(
            CleaningRecommendation(
                action_id="drop_duplicates",
                label="Drop duplicate rows",
                description=f"Remove {metadata.duplicate_rows} duplicate rows from the working dataset.",
                strategy="drop_duplicates",
            )
        )

    for item in missing_values:
        if item.missing_count == 0:
            continue
        if any(profile.column == item.column for profile in numeric_profiles):
            recommendations.append(
                CleaningRecommendation(
                    action_id=f"fill_numeric_median::{item.column}",
                    label=f"Fill missing values in {item.column}",
                    description=f"Impute missing numeric values in {item.column} with the median.",
                    strategy="fill_numeric_median",
                    column=item.column,
                )
            )
        else:
            recommendations.append(
                CleaningRecommendation(
                    action_id=f"fill_categorical_mode::{item.column}",
                    label=f"Fill missing values in {item.column}",
                    description=f"Impute missing categorical values in {item.column} with the most common label.",
                    strategy="fill_categorical_mode",
                    column=item.column,
                )
            )

    for item in numeric_profiles:
        if item.outlier_count > 0:
            recommendations.append(
                CleaningRecommendation(
                    action_id=f"cap_outliers::{item.column}",
                    label=f"Cap outliers in {item.column}",
                    description=f"Winsorize {item.column} to the IQR bounds to reduce extreme-value skew.",
                    strategy="cap_outliers",
                    column=item.column,
                    selected_by_default=item.outlier_count / max(item.count, 1) < 0.25,
                )
            )

    for item in categorical_profiles:
        normalized_values = [value for value, _ in item.top_values if value != "<missing>"]
        if len({value.strip().lower() for value in normalized_values}) < len(normalized_values):
            recommendations.append(
                CleaningRecommendation(
                    action_id=f"normalize_categories::{item.column}",
                    label=f"Standardize category labels in {item.column}",
                    description=f"Trim whitespace and normalize capitalization in {item.column}.",
                    strategy="normalize_categories",
                    column=item.column,
                )
            )

    for column in constant_columns:
        recommendations.append(
            CleaningRecommendation(
                action_id=f"drop_constant::{column}",
                label=f"Drop constant column {column}",
                description=f"Remove {column} because it carries no meaningful variation.",
                strategy="drop_constant",
                column=column,
                selected_by_default=False,
            )
        )

    for column, ratio in numeric_like_columns.items():
        recommendations.append(
            CleaningRecommendation(
                action_id=f"convert_numeric_text::{column}",
                label=f"Convert {column} to numeric",
                description=f"Parse numeric-looking text in {column} into numbers ({ratio:.0%} of non-null values look numeric).",
                strategy="convert_numeric_text",
                column=column,
            )
        )

    for column, ratio in datetime_like_columns.items():
        recommendations.append(
            CleaningRecommendation(
                action_id=f"convert_datetime_text::{column}",
                label=f"Convert {column} to datetime",
                description=f"Parse date-like text in {column} into datetimes ({ratio:.0%} of non-null values look date-like).",
                strategy="convert_datetime_text",
                column=column,
            )
        )

    return recommendations


def build_dataset_profile(dataframe: pd.DataFrame, file_name: str) -> DatasetProfile:
    dataframe = dataframe.copy()
    numerical_columns, categorical_columns, datetime_columns = _classify_columns(dataframe)
    business_highlights = _build_business_highlights(
        dataframe,
        numerical_columns,
        categorical_columns,
        datetime_columns,
    )
    missing_values = _build_missing_values(dataframe)
    numeric_profiles = _build_numeric_profiles(dataframe, numerical_columns)
    categorical_profiles = _build_categorical_profiles(dataframe, categorical_columns)
    numeric_like_columns, datetime_like_columns = _conversion_candidates(
        dataframe,
        categorical_columns,
    )

    metadata = DatasetMetadata(
        file_name=file_name,
        row_count=int(len(dataframe)),
        column_count=int(len(dataframe.columns)),
        memory_usage_bytes=int(dataframe.memory_usage(deep=True).sum()),
        duplicate_rows=int(dataframe.duplicated().sum()),
    )

    notes: list[str] = []
    if metadata.row_count > 50_000:
        notes.append("Large dataset detected. Visual generation may take longer than usual.")
    if not numerical_columns:
        notes.append("No numerical columns detected, so correlation and distribution analysis is limited.")
    if not categorical_columns:
        notes.append("No categorical columns detected.")
    quality_issues, constant_columns = _build_quality_issues(
        metadata,
        missing_values,
        numeric_profiles,
        categorical_profiles,
        numeric_like_columns,
        datetime_like_columns,
    )
    cleaning_recommendations = _build_cleaning_recommendations(
        metadata,
        missing_values,
        numeric_profiles,
        categorical_profiles,
        constant_columns,
        numeric_like_columns,
        datetime_like_columns,
    )
    if quality_issues:
        notes.append(f"Data quality scan found {len(quality_issues)} issue(s) worth reviewing.")

    return DatasetProfile(
        metadata=metadata,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
        datetime_columns=datetime_columns,
        business_highlights=business_highlights,
        missing_values=missing_values,
        numeric_profiles=numeric_profiles,
        categorical_profiles=categorical_profiles,
        top_correlations=_build_correlation_summary(dataframe, numerical_columns),
        quality_issues=quality_issues,
        cleaning_recommendations=cleaning_recommendations,
        constant_columns=constant_columns,
        notes=notes,
    )

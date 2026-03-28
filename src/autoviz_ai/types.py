from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DatasetMetadata:
    file_name: str
    row_count: int
    column_count: int
    memory_usage_bytes: int
    duplicate_rows: int


@dataclass(frozen=True)
class MissingValueSummary:
    column: str
    missing_count: int
    missing_percentage: float


@dataclass(frozen=True)
class NumericColumnProfile:
    column: str
    count: int
    mean: float | None
    median: float | None
    std: float | None
    min: float | None
    max: float | None
    q1: float | None
    q3: float | None
    iqr: float | None
    outlier_count: int


@dataclass(frozen=True)
class CategoricalColumnProfile:
    column: str
    unique_count: int
    top_values: list[tuple[str, int]]


@dataclass(frozen=True)
class CorrelationSummary:
    pair: str
    coefficient: float


@dataclass(frozen=True)
class DataQualityIssue:
    severity: str
    title: str
    description: str
    column: str | None = None


@dataclass(frozen=True)
class CleaningRecommendation:
    action_id: str
    label: str
    description: str
    strategy: str
    column: str | None = None
    selected_by_default: bool = True


@dataclass(frozen=True)
class DatasetProfile:
    metadata: DatasetMetadata
    numerical_columns: list[str]
    categorical_columns: list[str]
    datetime_columns: list[str]
    business_highlights: list[str]
    missing_values: list[MissingValueSummary]
    numeric_profiles: list[NumericColumnProfile]
    categorical_profiles: list[CategoricalColumnProfile]
    top_correlations: list[CorrelationSummary]
    quality_issues: list[DataQualityIssue]
    cleaning_recommendations: list[CleaningRecommendation]
    constant_columns: list[str]
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class InsightSection:
    title: str
    bullets: list[str]


@dataclass(frozen=True)
class GeneratedInsightSet:
    provider: str
    model: str
    sections: list[InsightSection]
    warning: str | None = None


@dataclass(frozen=True)
class ChartSpec:
    chart_id: str
    title: str
    chart_type: str
    figure: Any
    description: str
    rationale: str | None = None
    score: float = 0.0

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from autoviz_ai.config import load_config
from autoviz_ai.chart_guidance import recommend_charts
from autoviz_ai.cleaning import apply_cleaning_actions, dataframe_to_csv_bytes
from autoviz_ai.insights import generate_insights
from autoviz_ai.loader import load_dataframe
from autoviz_ai.profiler import build_dataset_profile
from autoviz_ai.types import CleaningRecommendation, DatasetProfile, GeneratedInsightSet
from autoviz_ai.viz import build_charts


st.set_page_config(page_title="Narrivue", page_icon="NV", layout="wide")

CONFIG = load_config()
PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "lasso2d",
        "select2d",
        "autoScale2d",
        "toggleSpikelines",
    ],
    "responsive": True,
}


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(28, 126, 214, 0.08), transparent 28%),
                radial-gradient(circle at top right, rgba(9, 77, 87, 0.10), transparent 24%),
                linear-gradient(180deg, #f4f7fb 0%, #eef3f8 100%);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1380px;
        }
        .hero-shell {
            background: linear-gradient(135deg, #0f2742 0%, #17395d 48%, #1f5f78 100%);
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 24px;
            padding: 28px 30px;
            color: #f8fbff;
            box-shadow: 0 22px 55px rgba(15, 39, 66, 0.18);
            margin-bottom: 1.4rem;
        }
        .landing-hero {
            position: relative;
            overflow: hidden;
            min-height: 360px;
        }
        .landing-hero::before {
            content: "";
            position: absolute;
            inset: -20% auto auto -10%;
            width: 320px;
            height: 320px;
            background: radial-gradient(circle, rgba(115, 197, 255, 0.28) 0%, rgba(115, 197, 255, 0) 72%);
            animation: floatOrb 10s ease-in-out infinite;
            pointer-events: none;
        }
        .landing-hero::after {
            content: "";
            position: absolute;
            right: -40px;
            top: 20px;
            width: 240px;
            height: 240px;
            background: radial-gradient(circle, rgba(109, 230, 199, 0.18) 0%, rgba(109, 230, 199, 0) 74%);
            animation: floatOrb 13s ease-in-out infinite reverse;
            pointer-events: none;
        }
        .hero-kicker {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: rgba(237, 244, 255, 0.78);
            margin-bottom: 0.55rem;
        }
        .hero-title {
            font-size: 2.15rem;
            line-height: 1.05;
            font-weight: 800;
            margin: 0 0 0.45rem 0;
        }
        .brand-mark {
            display: inline-flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 1rem;
            animation: riseIn 0.8s ease both;
        }
        .brand-chip {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 48px;
            height: 48px;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(112, 232, 214, 0.95) 0%, rgba(91, 187, 255, 0.95) 100%);
            color: #08213b;
            font-size: 1rem;
            font-weight: 900;
            letter-spacing: 0.08em;
            box-shadow: 0 12px 24px rgba(4, 20, 36, 0.18);
        }
        .brand-name {
            font-size: clamp(2.9rem, 7vw, 5.4rem);
            line-height: 0.95;
            font-weight: 900;
            letter-spacing: -0.05em;
            margin: 0;
            color: #ffffff;
            text-shadow: 0 8px 30px rgba(3, 18, 34, 0.22);
            animation: brandGlow 5.8s ease-in-out infinite;
        }
        .brand-subtitle {
            font-size: 0.94rem;
            line-height: 1.45;
            color: rgba(240, 247, 255, 0.72);
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-weight: 700;
            margin: 0.35rem 0 0 0;
        }
        .brand-headline {
            font-size: clamp(1.6rem, 3.4vw, 2.5rem);
            line-height: 1.08;
            font-weight: 800;
            margin: 0 0 0.7rem 0;
            color: #ffffff;
            max-width: 720px;
            animation: riseIn 0.95s ease both;
        }
        .hero-copy {
            font-size: 1rem;
            line-height: 1.65;
            color: rgba(241, 247, 255, 0.88);
            margin: 0;
            max-width: 760px;
        }
        .section-heading {
            font-size: 1.22rem;
            font-weight: 800;
            color: #0f2742;
            margin: 0 0 0.9rem 0;
        }
        .section-subtext {
            color: #587085;
            font-size: 0.96rem;
            line-height: 1.6;
            margin: -0.2rem 0 0.9rem 0;
        }
        .metric-card {
            background: rgba(255,255,255,0.88);
            border: 1px solid rgba(18, 47, 77, 0.08);
            border-radius: 18px;
            padding: 18px 18px 16px 18px;
            box-shadow: 0 12px 28px rgba(15, 39, 66, 0.06);
            min-height: 118px;
        }
        .metric-label {
            font-size: 0.8rem;
            color: #607286;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }
        .metric-value {
            font-size: 2rem;
            line-height: 1;
            color: #0f2742;
            font-weight: 800;
            margin-bottom: 0.45rem;
        }
        .metric-note {
            font-size: 0.92rem;
            line-height: 1.45;
            color: #5d7284;
        }
        .panel-card {
            background: rgba(255,255,255,0.9);
            border: 1px solid rgba(18, 47, 77, 0.08);
            border-radius: 20px;
            padding: 18px 20px;
            box-shadow: 0 12px 28px rgba(15, 39, 66, 0.06);
            margin-bottom: 1rem;
        }
        .panel-title {
            font-size: 1rem;
            font-weight: 800;
            color: #0f2742;
            margin-bottom: 0.65rem;
        }
        .insight-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.98) 0%, rgba(246,249,252,0.95) 100%);
            border: 1px solid rgba(18, 47, 77, 0.08);
            border-radius: 18px;
            padding: 18px 18px 14px 18px;
            box-shadow: 0 10px 24px rgba(15, 39, 66, 0.05);
            margin-bottom: 0.9rem;
        }
        .insight-title {
            font-size: 1rem;
            font-weight: 800;
            color: #0f2742;
            margin-bottom: 0.55rem;
        }
        .insight-list {
            margin: 0;
            padding-left: 1.05rem;
            color: #304759;
            line-height: 1.65;
        }
        .chart-shell {
            background: rgba(255,255,255,0.92);
            border: 1px solid rgba(18, 47, 77, 0.08);
            border-radius: 20px;
            padding: 16px 16px 8px 16px;
            box-shadow: 0 12px 28px rgba(15, 39, 66, 0.06);
            margin-bottom: 1rem;
        }
        .landing-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 16px;
            margin-top: 1rem;
        }
        .landing-layout {
            display: grid;
            grid-template-columns: minmax(0, 1.25fr) minmax(320px, 0.75fr);
            gap: 22px;
            align-items: stretch;
        }
        .landing-card {
            background: rgba(255,255,255,0.9);
            border: 1px solid rgba(18, 47, 77, 0.08);
            border-radius: 20px;
            padding: 18px 18px 16px 18px;
            box-shadow: 0 12px 28px rgba(15, 39, 66, 0.06);
        }
        .landing-card.reveal {
            animation: riseIn 0.8s ease both;
        }
        .landing-card.reveal:nth-child(2) {
            animation-delay: 0.08s;
        }
        .landing-card.reveal:nth-child(3) {
            animation-delay: 0.16s;
        }
        .landing-title {
            font-size: 1rem;
            font-weight: 800;
            color: #0f2742;
            margin-bottom: 0.45rem;
        }
        .landing-copy {
            color: #5d7284;
            font-size: 0.94rem;
            line-height: 1.6;
            margin: 0;
        }
        .landing-points {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 12px;
            margin-top: 1.2rem;
        }
        .landing-point {
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 16px;
            padding: 14px 15px;
            color: rgba(241, 247, 255, 0.92);
            backdrop-filter: blur(8px);
        }
        .landing-point strong {
            display: block;
            font-size: 0.9rem;
            margin-bottom: 0.28rem;
        }
        .landing-point span {
            font-size: 0.88rem;
            line-height: 1.55;
            color: rgba(236, 244, 255, 0.78);
        }
        .mock-board {
            position: relative;
            border-radius: 24px;
            padding: 18px;
            background: linear-gradient(180deg, rgba(255,255,255,0.16) 0%, rgba(255,255,255,0.08) 100%);
            border: 1px solid rgba(255,255,255,0.14);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.12), 0 24px 40px rgba(5, 18, 35, 0.22);
            backdrop-filter: blur(10px);
            animation: riseIn 0.95s ease both;
        }
        .mock-topline {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 14px;
        }
        .mock-kpi {
            background: rgba(255,255,255,0.13);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 16px;
            padding: 12px 12px 10px 12px;
        }
        .mock-kpi-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: rgba(237, 244, 255, 0.66);
            margin-bottom: 0.4rem;
        }
        .mock-kpi-value {
            font-size: 1.25rem;
            font-weight: 800;
            color: #ffffff;
        }
        .mock-stack {
            display: grid;
            gap: 12px;
        }
        .mock-panel {
            background: rgba(8, 21, 39, 0.34);
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 18px;
            padding: 14px;
        }
        .mock-panel-title {
            color: rgba(241, 247, 255, 0.92);
            font-size: 0.88rem;
            font-weight: 700;
            margin-bottom: 0.75rem;
        }
        .mock-bars {
            display: grid;
            gap: 8px;
        }
        .mock-bar {
            height: 12px;
            border-radius: 999px;
            background: linear-gradient(90deg, rgba(91, 187, 255, 0.96) 0%, rgba(112, 232, 214, 0.92) 100%);
            animation: pulseBar 4s ease-in-out infinite;
        }
        .mock-line {
            position: relative;
            height: 120px;
            border-radius: 16px;
            background:
                linear-gradient(rgba(255,255,255,0.08) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255,255,255,0.05) 1px, transparent 1px);
            background-size: 100% 28px, 56px 100%;
            overflow: hidden;
        }
        .mock-line svg {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
        }
        .workflow-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            margin-top: 1rem;
        }
        .workflow-step {
            background: rgba(255,255,255,0.9);
            border: 1px solid rgba(18, 47, 77, 0.08);
            border-radius: 18px;
            padding: 18px;
            box-shadow: 0 12px 28px rgba(15, 39, 66, 0.05);
            animation: riseIn 0.8s ease both;
        }
        .workflow-step:nth-child(2) {
            animation-delay: 0.06s;
        }
        .workflow-step:nth-child(3) {
            animation-delay: 0.12s;
        }
        .workflow-step:nth-child(4) {
            animation-delay: 0.18s;
        }
        .workflow-number {
            width: 32px;
            height: 32px;
            border-radius: 999px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, #0f2742 0%, #1f5f78 100%);
            color: #ffffff;
            font-weight: 800;
            font-size: 0.85rem;
            margin-bottom: 0.8rem;
        }
        .workflow-title {
            font-size: 0.98rem;
            font-weight: 800;
            color: #0f2742;
            margin-bottom: 0.4rem;
        }
        .workflow-copy {
            color: #5d7284;
            font-size: 0.92rem;
            line-height: 1.6;
            margin: 0;
        }
        .chart-meta {
            color: #607286;
            font-size: 0.92rem;
            line-height: 1.55;
            margin-bottom: 0.7rem;
        }
        .mini-note {
            font-size: 0.85rem;
            color: #71879a;
            line-height: 1.55;
        }
        div[data-testid="stDataFrame"] {
            border-radius: 16px;
            overflow: hidden;
            border: 1px solid rgba(18, 47, 77, 0.08);
        }
        @media (max-width: 900px) {
            .landing-layout,
            .landing-grid {
                grid-template-columns: 1fr;
            }
            .landing-points,
            .workflow-grid {
                grid-template-columns: 1fr;
            }
            .mock-topline {
                grid-template-columns: 1fr;
            }
        }
        @keyframes riseIn {
            from {
                opacity: 0;
                transform: translateY(18px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        @keyframes floatOrb {
            0%,
            100% {
                transform: translate3d(0, 0, 0) scale(1);
            }
            50% {
                transform: translate3d(18px, 16px, 0) scale(1.05);
            }
        }
        @keyframes pulseBar {
            0%,
            100% {
                transform: scaleX(0.98);
                opacity: 0.82;
            }
            50% {
                transform: scaleX(1);
                opacity: 1;
            }
        }
        @keyframes brandGlow {
            0%,
            100% {
                transform: translateY(0);
                text-shadow: 0 8px 30px rgba(3, 18, 34, 0.22);
            }
            50% {
                transform: translateY(-2px);
                text-shadow: 0 12px 34px rgba(91, 187, 255, 0.22);
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _provider_status_text() -> str:
    euri_ready = bool(CONFIG.euri_api_key)
    openai_ready = bool(CONFIG.openai_api_key)
    return (
        f"Provider mode: {CONFIG.ai_provider} | "
        f"Euri key: {'set' if euri_ready else 'missing'} | "
        f"OpenAI key: {'set' if openai_ready else 'missing'}"
    )


def _initialize_state() -> None:
    defaults = {
        "file_name": None,
        "file_bytes": None,
        "original_dataframe": None,
        "dataframe": None,
        "selected_columns": [],
        "analysis_signature": None,
        "profile": None,
        "charts": [],
        "insight_cache": {},
        "cleaning_summary": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _format_number(value: float | int | None) -> str:
    if value is None:
        return "-"
    absolute = abs(float(value))
    if absolute >= 1_000_000:
        return f"{value/1_000_000:.2f}M"
    if absolute >= 1_000:
        return f"{value/1_000:.1f}K"
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:.2f}"


def _render_metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_header(title: str, subtitle: str | None = None) -> None:
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-subtext">{subtitle}</div>', unsafe_allow_html=True)


def _render_bullets(items: Iterable[str]) -> str:
    bullets = "".join(f"<li>{item}</li>" for item in items)
    return f'<ul class="insight-list">{bullets}</ul>'


def _business_metric_value(profile: DatasetProfile, preferred_names: list[str]) -> float | None:
    lookup = {item.column.lower(): item for item in profile.numeric_profiles}
    for name in preferred_names:
        match = lookup.get(name.lower())
        if match and match.count > 0 and match.mean is not None:
            return match.mean
    return None


def _reset_analysis_state(file_name: str, file_bytes: bytes, dataframe: pd.DataFrame) -> None:
    st.session_state.file_name = file_name
    st.session_state.file_bytes = file_bytes
    st.session_state.original_dataframe = dataframe.copy()
    st.session_state.dataframe = dataframe
    st.session_state.selected_columns = list(dataframe.columns)
    st.session_state.analysis_signature = None
    st.session_state.profile = None
    st.session_state.charts = []
    st.session_state.insight_cache = {}
    st.session_state.cleaning_summary = []


def _filtered_dataframe(dataframe: pd.DataFrame, selected_columns: list[str]) -> pd.DataFrame:
    if not selected_columns:
        return dataframe.copy()
    return dataframe[selected_columns].copy()


def _chart_limit_for_profile(profile: DatasetProfile, candidate_count: int) -> int:
    limit = 4
    if profile.datetime_columns:
        limit += 1
    if profile.numerical_columns and profile.categorical_columns:
        limit += 1
    if profile.metadata.row_count < 25:
        limit = max(3, limit - 1)
    return max(3, min(limit, 6, candidate_count))


def _build_analysis(dataframe: pd.DataFrame, file_name: str) -> tuple[DatasetProfile, list]:
    profile = build_dataset_profile(dataframe, file_name=file_name)
    candidate_charts = build_charts(dataframe, profile)
    chart_limit = _chart_limit_for_profile(profile, len(candidate_charts))
    recommended_charts = recommend_charts(
        profile,
        candidate_charts,
        provider=CONFIG.ai_provider,
        openai_api_key=CONFIG.openai_api_key,
        openai_model=CONFIG.openai_model,
        euri_api_key=CONFIG.euri_api_key,
        euri_model=CONFIG.euri_model,
        limit=chart_limit,
    )
    return profile, recommended_charts


def _analysis_signature(file_name: str, selected_columns: list[str]) -> str:
    return f"{file_name}:{'|'.join(selected_columns)}"


def _render_overview(profile: DatasetProfile, dataframe: pd.DataFrame) -> None:
    metadata = profile.metadata
    _render_section_header(
        "Dataset Overview",
        "A structured view of schema quality, completeness, and descriptive statistics behind the executive readout.",
    )

    metrics = st.columns(4)
    with metrics[0]:
        _render_metric_card("Rows", _format_number(metadata.row_count), "Records included in the current analysis scope.")
    with metrics[1]:
        _render_metric_card("Columns", _format_number(metadata.column_count), "Fields currently available for profiling and charting.")
    with metrics[2]:
        _render_metric_card("Duplicate Rows", _format_number(metadata.duplicate_rows), "Repeated records that may distort totals, trends, or segment rankings.")
    with metrics[3]:
        _render_metric_card("Memory Usage", f"{metadata.memory_usage_bytes / 1024:.1f} KB", "Working memory footprint for the selected dataset slice.")

    for note in profile.notes:
        st.info(note)

    dtypes_frame = pd.DataFrame(
        {
            "column": dataframe.columns,
            "dtype": [str(dtype) for dtype in dataframe.dtypes],
        }
    )
    missing_frame = pd.DataFrame([item.__dict__ for item in profile.missing_values])
    sample_rows = dataframe.head(CONFIG.sample_rows)

    left, right = st.columns(2)
    with left:
        st.subheader("Column Types")
        st.dataframe(dtypes_frame, use_container_width=True, hide_index=True)
    with right:
        st.subheader("Missing Values")
        st.dataframe(missing_frame, use_container_width=True, hide_index=True)

    st.subheader("Sample Rows")
    st.dataframe(sample_rows, use_container_width=True)

    numeric_frame = pd.DataFrame([item.__dict__ for item in profile.numeric_profiles])
    categorical_frame = pd.DataFrame(
        [
            {
                "column": item.column,
                "unique_count": item.unique_count,
                "top_values": ", ".join(f"{value} ({count})" for value, count in item.top_values[:5]),
            }
            for item in profile.categorical_profiles
        ]
    )

    if not numeric_frame.empty:
        st.subheader("Numeric Summary")
        st.dataframe(numeric_frame, use_container_width=True, hide_index=True)
    if not categorical_frame.empty:
        st.subheader("Categorical Summary")
        st.dataframe(categorical_frame, use_container_width=True, hide_index=True)


def _render_snapshot_chart_grid(charts: list) -> None:
    for index in range(0, len(charts), 2):
        columns = st.columns(2)
        for offset, chart in enumerate(charts[index : index + 2]):
            with columns[offset]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="panel-title">{chart.title}</div>'
                        f'<div class="chart-meta">{chart.description}</div>',
                        unsafe_allow_html=True,
                    )
                    st.plotly_chart(
                        chart.figure,
                        use_container_width=True,
                        config=PLOTLY_CONFIG,
                        key=f"snapshot-{chart.chart_id}",
                    )
                    if chart.rationale:
                        st.markdown(
                            f'<div class="mini-note"><strong>Why this belongs here:</strong> {chart.rationale}</div>',
                            unsafe_allow_html=True,
                        )


def _render_insights(insights: GeneratedInsightSet) -> None:
    _render_section_header(
        "Executive Briefing",
        "Narrative insights structured for founders, investors, and senior leadership, with emphasis on what matters and what to do next.",
    )
    if insights.warning:
        st.warning(insights.warning)
    st.caption(f"Provider: {insights.provider} | Model: {insights.model}")
    for section in insights.sections:
        bullets = section.bullets or ["No notable findings."]
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-title">{section.title}</div>
                {_render_bullets(bullets)}
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_quality_section(profile: DatasetProfile) -> None:
    _render_section_header(
        "Data Quality & Cleaning",
        "Controls and recommendations to improve confidence before the dashboard is used in external or leadership-facing reviews.",
    )
    top_metrics = st.columns(4)
    with top_metrics[0]:
        _render_metric_card("Quality Issues", _format_number(len(profile.quality_issues)), "Potential data risks detected across completeness, consistency, and signal quality.")
    with top_metrics[1]:
        _render_metric_card("Recommended Fixes", _format_number(len(profile.cleaning_recommendations)), "Suggested cleaning actions to improve reliability before presentation.")
    with top_metrics[2]:
        _render_metric_card("Duplicate Rows", _format_number(profile.metadata.duplicate_rows), "Records that can inflate totals, trends, or contribution shares.")
    with top_metrics[3]:
        _render_metric_card("Constant Columns", _format_number(len(profile.constant_columns)), "Fields that add little analytical value in the current dataset.")

    if profile.quality_issues:
        issues_frame = pd.DataFrame(
            [
                {
                    "severity": item.severity,
                    "title": item.title,
                    "column": item.column or "-",
                    "description": item.description,
                }
                for item in profile.quality_issues
            ]
        )
        st.subheader("Detected Issues")
        st.dataframe(issues_frame, use_container_width=True, hide_index=True)
    else:
        st.success("No major structural issues were detected in the current dataset selection.")

    recommendations = profile.cleaning_recommendations
    if recommendations:
        st.subheader("Recommended Cleaning Actions")
        selected_default = [
            action.action_id for action in recommendations if action.selected_by_default
        ]
        selected_actions = st.multiselect(
            "Choose cleaning actions to apply",
            options=[action.action_id for action in recommendations],
            default=selected_default,
            format_func=lambda action_id: next(
                action.label for action in recommendations if action.action_id == action_id
            ),
            key="selected_cleaning_actions",
        )
        recommendations_frame = pd.DataFrame(
            [
                {
                    "label": action.label,
                    "strategy": action.strategy,
                    "column": action.column or "-",
                    "selected_by_default": action.selected_by_default,
                    "description": action.description,
                }
                for action in recommendations
            ]
        )
        st.dataframe(recommendations_frame, use_container_width=True, hide_index=True)

        apply_col, reset_col, export_col = st.columns(3)
        with apply_col:
            if st.button("Apply Selected Cleaning", use_container_width=True):
                cleaned_frame, summaries = apply_cleaning_actions(
                    st.session_state.dataframe,
                    recommendations,
                    selected_actions,
                )
                st.session_state.dataframe = cleaned_frame
                st.session_state.selected_columns = list(cleaned_frame.columns)
                st.session_state.analysis_signature = None
                st.session_state.profile = None
                st.session_state.charts = []
                st.session_state.insight_cache = {}
                st.session_state.cleaning_summary = summaries
                st.rerun()
        with reset_col:
            if st.button("Reset to Original Data", use_container_width=True):
                st.session_state.dataframe = st.session_state.original_dataframe.copy()
                st.session_state.selected_columns = list(st.session_state.dataframe.columns)
                st.session_state.analysis_signature = None
                st.session_state.profile = None
                st.session_state.charts = []
                st.session_state.insight_cache = {}
                st.session_state.cleaning_summary = []
                st.rerun()
        with export_col:
            st.download_button(
                "Download Cleaned CSV",
                data=dataframe_to_csv_bytes(st.session_state.dataframe),
                file_name=f"cleaned_{st.session_state.file_name.rsplit('.', 1)[0]}.csv",
                mime="text/csv",
                use_container_width=True,
            )
    else:
        st.info("No cleaning actions are currently recommended for this dataset.")

    if st.session_state.cleaning_summary:
        st.subheader("Last Applied Cleaning Summary")
        for item in st.session_state.cleaning_summary:
            st.markdown(f"- {item}")


def _render_analysis_snapshot(charts: list, insights: GeneratedInsightSet | None) -> None:
    _render_section_header(
        "Executive Snapshot",
        "An immediate read on the dataset, the current narrative direction, and the analyst-selected visuals most worth showing in a leadership review.",
    )
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Top Visual</div>', unsafe_allow_html=True)
        if charts:
            st.markdown(
                f'<div class="chart-meta"><strong>{charts[0].title}</strong><br>{charts[0].description}</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(charts[0].figure, use_container_width=True, config=PLOTLY_CONFIG)
        else:
            st.warning("No charts were generated for the current column selection.")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Board-Ready Narrative</div>', unsafe_allow_html=True)
        if insights is None:
            st.info("Insights will appear after the first successful analysis run.")
        else:
            st.markdown(
                f'<div class="mini-note">Insight provider: {insights.provider} | Model: {insights.model}</div>',
                unsafe_allow_html=True,
            )
            if insights.warning:
                st.warning(insights.warning)
            preview_sections = [section for section in insights.sections if section.bullets][:2]
            if not preview_sections:
                st.info("No insight bullets were returned.")
            else:
                for section in preview_sections:
                    st.markdown(
                        f"""
                        <div class="insight-card">
                            <div class="insight-title">{section.title}</div>
                            {_render_bullets(section.bullets[:2])}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="panel-card"><div class="panel-title">Analyst-Selected Visuals</div>'
        '<div class="chart-meta">A concise set of charts chosen to support the executive story with business context, not generic exploration.</div></div>',
        unsafe_allow_html=True,
    )
    if charts:
        _render_snapshot_chart_grid(charts)
    else:
        st.warning("No charts were generated for the current column selection.")


def _render_executive_header(profile: DatasetProfile, insights: GeneratedInsightSet) -> None:
    headline = "Investor-Ready Performance Narrative"
    summary_line = (
        profile.business_highlights[0]
        if profile.business_highlights
        else "A structured management review of current performance, data confidence, and strategic actions."
    )
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-kicker">Narrivue Executive Dashboard</div>
            <div class="hero-title">{headline}</div>
            <p class="hero-copy">{summary_line}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    primary_metrics = st.columns(4)
    revenue_avg = _business_metric_value(profile, ["Revenue", "Sales"])
    profit_avg = _business_metric_value(profile, ["Profit"])
    cost_avg = _business_metric_value(profile, ["Cost"])
    margin_value = None
    if revenue_avg not in (None, 0) and profit_avg is not None:
        margin_value = (profit_avg / revenue_avg) * 100

    with primary_metrics[0]:
        _render_metric_card("Avg Revenue", _format_number(revenue_avg), "Typical revenue level across observed records.")
    with primary_metrics[1]:
        _render_metric_card("Avg Profit", _format_number(profit_avg), "Typical profit contribution per observed record.")
    with primary_metrics[2]:
        margin_display = f"{margin_value:.1f}%" if margin_value is not None else "-"
        _render_metric_card("Indicative Margin", margin_display, "Approximate profit share relative to average revenue.")
    with primary_metrics[3]:
        _render_metric_card("Briefing Sections", _format_number(len(insights.sections)), "Structured narrative blocks prepared for leadership review.")


def _render_empty_dashboard() -> None:
    st.markdown(
        """
        <div class="hero-shell landing-hero">
            <div class="landing-layout">
                <div>
                    <div class="brand-mark">
                        <div class="brand-chip">NV</div>
                        <div>
                            <div class="brand-name">Narrivue</div>
                            <div class="brand-subtitle">Executive Analytics Platform</div>
                        </div>
                    </div>
                    <div class="brand-headline">Turn raw business data into a board-ready story</div>
                    <p class="hero-copy">
                        Upload a CSV or Excel file and get an executive dashboard that translates
                        messy business data into meaningful visuals, strategic takeaways, and
                        leadership-ready narrative guidance.
                    </p>
                    <div class="landing-points">
                        <div class="landing-point">
                            <strong>Curated visuals</strong>
                            <span>Prioritizes business charts that explain revenue, margin, segment performance, and momentum.</span>
                        </div>
                        <div class="landing-point">
                            <strong>Executive insights</strong>
                            <span>Frames findings like a data analyst supporting founders, senior leadership, or investors.</span>
                        </div>
                        <div class="landing-point">
                            <strong>Data quality controls</strong>
                            <span>Flags missing values, inconsistency, and cleaning priorities before decisions are made.</span>
                        </div>
                        <div class="landing-point">
                            <strong>Presentation flow</strong>
                            <span>Combines snapshot metrics, recommended visuals, and briefing notes in one place.</span>
                        </div>
                    </div>
                </div>
                <div class="mock-board">
                    <div class="mock-topline">
                        <div class="mock-kpi">
                            <div class="mock-kpi-label">Revenue Signal</div>
                            <div class="mock-kpi-value">$2.84M</div>
                        </div>
                        <div class="mock-kpi">
                            <div class="mock-kpi-label">Margin Trend</div>
                            <div class="mock-kpi-value">18.6%</div>
                        </div>
                        <div class="mock-kpi">
                            <div class="mock-kpi-label">Top Region</div>
                            <div class="mock-kpi-value">North</div>
                        </div>
                    </div>
                    <div class="mock-stack">
                        <div class="mock-panel">
                            <div class="mock-panel-title">Revenue by Segment</div>
                            <div class="mock-bars">
                                <div class="mock-bar" style="width: 88%;"></div>
                                <div class="mock-bar" style="width: 72%;"></div>
                                <div class="mock-bar" style="width: 59%;"></div>
                                <div class="mock-bar" style="width: 43%;"></div>
                            </div>
                        </div>
                        <div class="mock-panel">
                            <div class="mock-panel-title">Momentum Trend</div>
                            <div class="mock-line">
                                <svg viewBox="0 0 320 120" preserveAspectRatio="none" aria-hidden="true">
                                    <polyline
                                        fill="none"
                                        stroke="rgba(112, 232, 214, 0.95)"
                                        stroke-width="4"
                                        stroke-linecap="round"
                                        stroke-linejoin="round"
                                        points="8,92 42,84 75,88 108,64 142,69 176,46 210,54 244,34 278,42 312,18"
                                    />
                                </svg>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="landing-grid">
            <div class="landing-card reveal">
                <div class="landing-title">Executive Snapshot</div>
                <p class="landing-copy">High-level KPI cards, strongest supporting visual, analyst-selected charts, and an immediate briefing summary that frames the business narrative fast.</p>
            </div>
            <div class="landing-card reveal">
                <div class="landing-title">Analyst Chart Selection</div>
                <p class="landing-copy">Narrivue prioritizes the charts a senior data analyst would bring into a decision-making review, with business value ahead of chart novelty.</p>
            </div>
            <div class="landing-card reveal">
                <div class="landing-title">AI Briefing</div>
                <p class="landing-copy">Investor-style insights, if-then scenarios, strategy suggestions, and analyst recommendations generated from your dataset.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-heading" style="margin-top: 1.5rem;">How The Experience Flows</div>
        <div class="workflow-grid">
            <div class="workflow-step">
                <div class="workflow-number">1</div>
                <div class="workflow-title">Upload</div>
                <p class="workflow-copy">Bring in a CSV or Excel file directly from the sidebar without storing it as a project asset.</p>
            </div>
            <div class="workflow-step">
                <div class="workflow-number">2</div>
                <div class="workflow-title">Profile</div>
                <p class="workflow-copy">Narrivue scans structure, completeness, numeric behavior, segmentation fields, and quality risks.</p>
            </div>
            <div class="workflow-step">
                <div class="workflow-number">3</div>
                <div class="workflow-title">Curate</div>
                <p class="workflow-copy">The app selects the visuals most likely to explain the story clearly to decision-makers.</p>
            </div>
            <div class="workflow-step">
                <div class="workflow-number">4</div>
                <div class="workflow-title">Brief</div>
                <p class="workflow-copy">AI or rule-based analysis turns the data into recommendations, scenarios, and strategic direction.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info("Upload a dataset from the sidebar to generate the first executive-ready dashboard.")


def _clear_session() -> None:
    st.session_state.file_name = None
    st.session_state.file_bytes = None
    st.session_state.original_dataframe = None
    st.session_state.dataframe = None
    st.session_state.selected_columns = []
    st.session_state.analysis_signature = None
    st.session_state.profile = None
    st.session_state.charts = []
    st.session_state.insight_cache = {}
    st.session_state.cleaning_summary = []


def main() -> None:
    _initialize_state()
    _inject_styles()

    with st.sidebar:
        st.header("Dataset Controls")
        st.caption(_provider_status_text())
        if not CONFIG.euri_api_key and not CONFIG.openai_api_key:
            st.warning(
                "No API key detected. Add `.env` or `.streamlit/secrets.toml` with `EURI_API_KEY` or `OPENAI_API_KEY`."
            )
        uploaded_file = st.file_uploader(
            "Upload dataset",
            type=["csv", "xlsx"],
            help=f"Supported formats: CSV, XLSX. Max size: {CONFIG.max_upload_size_mb} MB.",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            if (
                uploaded_file.name != st.session_state.file_name
                or file_bytes != st.session_state.file_bytes
            ):
                try:
                    dataframe = load_dataframe(
                        file_name=uploaded_file.name,
                        file_bytes=file_bytes,
                        max_upload_size_mb=CONFIG.max_upload_size_mb,
                    )
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    _reset_analysis_state(uploaded_file.name, file_bytes, dataframe)
                    st.success("Dataset loaded successfully.")

        if st.session_state.dataframe is not None:
            st.caption(f"Loaded file: {st.session_state.file_name}")
            selected_columns = st.multiselect(
                "Columns to analyze",
                options=list(st.session_state.dataframe.columns),
                default=st.session_state.selected_columns or list(st.session_state.dataframe.columns),
            )
            st.session_state.selected_columns = selected_columns or list(st.session_state.dataframe.columns)

            if st.button("Re-run analysis", use_container_width=True):
                st.session_state.analysis_signature = None
                st.session_state.profile = None
                st.session_state.charts = []

            if st.button("Clear session", use_container_width=True):
                _clear_session()
                st.rerun()

    if st.session_state.dataframe is None:
        _render_empty_dashboard()
        return

    filtered_frame = _filtered_dataframe(st.session_state.dataframe, st.session_state.selected_columns)
    current_signature = _analysis_signature(st.session_state.file_name, list(filtered_frame.columns))

    if st.session_state.analysis_signature != current_signature or st.session_state.profile is None:
        st.session_state.profile, st.session_state.charts = _build_analysis(
            filtered_frame,
            st.session_state.file_name,
        )
        st.session_state.analysis_signature = current_signature

    if current_signature not in st.session_state.insight_cache:
        with st.spinner("Generating insights..."):
            st.session_state.insight_cache[current_signature] = generate_insights(
                st.session_state.profile,
                provider=CONFIG.ai_provider,
                openai_api_key=CONFIG.openai_api_key,
                openai_model=CONFIG.openai_model,
                euri_api_key=CONFIG.euri_api_key,
                euri_model=CONFIG.euri_model,
            )

    active_insights = st.session_state.insight_cache[current_signature]

    _render_executive_header(st.session_state.profile, active_insights)
    view = st.radio(
        "Dashboard View",
        options=[
            "Executive Snapshot",
            "Executive Briefing",
            "Data Quality & Cleaning",
            "Dataset Overview",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "Executive Snapshot":
        _render_analysis_snapshot(st.session_state.charts, active_insights)
    elif view == "Executive Briefing":
        _render_insights(active_insights)
    elif view == "Data Quality & Cleaning":
        _render_quality_section(st.session_state.profile)
    else:
        _render_overview(st.session_state.profile, filtered_frame)


if __name__ == "__main__":
    main()

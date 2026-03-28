from __future__ import annotations

import json
from typing import Any

import requests
from openai import OpenAI

from autoviz_ai.prompts import build_insight_prompt
from autoviz_ai.types import DatasetProfile, GeneratedInsightSet, InsightSection


SECTION_ORDER = [
    ("Executive Summary", "executive_summary"),
    ("Key Opportunities", "key_opportunities"),
    ("Possible Risks", "possible_risks"),
    ("Management Actions", "management_actions"),
    ("Confidence Notes", "confidence_notes"),
    ("Data Quality", "data_quality"),
    ("Cleaning Priorities", "cleaning_priorities"),
    ("Trends", "trends"),
    ("Correlations", "correlations"),
    ("Anomalies", "anomalies"),
    ("Distribution Notes", "distribution_notes"),
    ("If-Then Scenarios", "if_then_scenarios"),
    ("Strategy Suggestions", "strategy_suggestions"),
    ("Recommendations", "recommendations"),
]
EURI_CHAT_COMPLETIONS_URL = "https://api.euron.one/api/v1/euri/chat/completions"


def _numeric_profile_map(profile: DatasetProfile) -> dict[str, Any]:
    return {item.column.lower(): item for item in profile.numeric_profiles}


def _fallback_insights(profile: DatasetProfile, warning: str | None = None) -> GeneratedInsightSet:
    numeric_lookup = _numeric_profile_map(profile)
    executive_summary = profile.business_highlights[:3] or [
        "The dataset supports a directional business readout, but stronger commercial conclusions will depend on the most decision-relevant metrics and segments."
    ]
    key_opportunities: list[str] = []
    possible_risks: list[str] = []
    management_actions: list[str] = []
    confidence_notes: list[str] = []

    top_missing = [
        f"{item.column} has {item.missing_percentage}% missing values, which weakens confidence in any leadership decision tied to that metric."
        for item in profile.missing_values[:3]
        if item.missing_count > 0
    ] or ["Data completeness looks stable enough that the current readout can be used for directional business decisions."]
    quality_findings = [
        f"{item.title}: {item.description}" for item in profile.quality_issues[:4]
    ] or ["The quality scan did not flag major structural issues that would undermine a high-level management readout."]
    cleaning_priorities = [
        f"{item.label}: {item.description}"
        for item in profile.cleaning_recommendations[:4]
    ] or ["No urgent cleaning steps stand out before using this dataset for executive review."]

    revenue_profile = numeric_lookup.get("revenue") or numeric_lookup.get("sales")
    profit_profile = numeric_lookup.get("profit")
    cost_profile = numeric_lookup.get("cost")

    if revenue_profile and revenue_profile.mean and revenue_profile.mean > 0:
        key_opportunities.append(
            f"{revenue_profile.column} shows enough scale and range to support segment-level growth targeting rather than broad undifferentiated expansion."
        )
    if profit_profile and profit_profile.mean and profit_profile.mean > 0:
        key_opportunities.append(
            f"{profit_profile.column} remains positive on average, which suggests the business has room to scale the strongest segments without relying purely on topline growth."
        )
    if profile.top_correlations:
        key_opportunities.append(
            f"The relationship between {profile.top_correlations[0].pair} is strong enough to support tighter leading-indicator monitoring and earlier intervention."
        )
    if not key_opportunities:
        key_opportunities.append(
            "The clearest opportunity is to sharpen segment-level analysis so leadership can identify where performance is strongest and concentrate effort there."
        )

    for item in profile.missing_values[:4]:
        if item.missing_percentage >= 10:
            possible_risks.append(
                f"{item.column} has {item.missing_percentage}% missing values, creating a material confidence risk if leadership treats that metric as fully reliable."
            )
    if profile.metadata.duplicate_rows > 0:
        possible_risks.append(
            "Duplicate rows are present, which could overstate growth, contribution, or segment rankings in an external presentation."
        )
    if cost_profile and revenue_profile and cost_profile.mean and revenue_profile.mean and cost_profile.mean >= revenue_profile.mean * 0.85:
        possible_risks.append(
            "Average cost appears close to average revenue, which points to margin pressure and limited room for execution error."
        )
    high_outlier_columns = [item for item in profile.numeric_profiles if item.outlier_count > 0]
    if high_outlier_columns:
        possible_risks.append(
            f"{high_outlier_columns[0].column} contains visible outliers, so a small number of extreme records may be shaping the narrative more than normal operating performance."
        )
    top_category = next((item for item in profile.categorical_profiles if item.top_values), None)
    if top_category and top_category.top_values:
        top_share = top_category.top_values[0][1] / max(profile.metadata.row_count, 1)
        if top_share >= 0.45:
            possible_risks.append(
                f"{top_category.column} is concentrated in {top_category.top_values[0][0]}, which suggests the business may be overly reliant on a narrow segment."
            )
    if not possible_risks:
        possible_risks.append(
            "No immediate structural risk dominates the current readout, but leadership should still validate the strongest segments before scaling decisions are made."
        )

    if possible_risks:
        management_actions.append(
            "Use the executive snapshot to separate durable performance signals from data-quality or concentration-driven distortions before committing to strategic moves."
        )
    if cleaning_priorities:
        management_actions.append(
            "Resolve the highest-priority data issues first so management decisions rest on the most credible metrics rather than on partially reliable fields."
        )
    if revenue_profile and profit_profile:
        management_actions.append(
            "Review the strongest revenue and profit segments together so leadership backs growth areas that are scaling with healthy economics, not just volume."
        )
    if not management_actions:
        management_actions.append(
            "Start with the highest-contribution metrics and segments, then validate whether the current performance pattern holds after cleaning and segmentation checks."
        )

    if top_missing and "stable enough" not in top_missing[0].lower():
        confidence_notes.append(
            "This readout is strategically useful, but parts of it should be treated as directional until the most important missing-value issues are resolved."
        )
    else:
        confidence_notes.append(
            "The current readout is strong enough for directional management discussion, especially at the summary and segment-comparison level."
        )
    if profile.metadata.row_count < 50:
        confidence_notes.append(
            "The dataset is relatively small, so leadership should be careful about drawing broad conclusions from limited coverage."
        )
    if profile.metadata.duplicate_rows > 0:
        confidence_notes.append(
            "Duplicate records reduce confidence in precise totals and rankings until they are cleaned."
        )

    strongest_correlations = [
        f"{item.pair} moves together with correlation {item.coefficient}, suggesting a potentially meaningful business relationship worth monitoring."
        for item in profile.top_correlations[:3]
    ] or ["No strong metric relationships stand out enough yet to shape a management narrative."]

    anomalies = [
        f"{item.column} shows approximately {item.outlier_count} outlier records, which may indicate exceptional wins, losses, or operational irregularities."
        for item in profile.numeric_profiles[:5]
        if item.outlier_count > 0
    ] or ["No major outlier clusters stand out, suggesting the current performance pattern is relatively stable."]

    trends: list[str] = []
    if profile.datetime_columns and profile.numerical_columns:
        trends.append(
            f"Trend analysis is available using {profile.datetime_columns[0]} against {profile.numerical_columns[0]}, which should help leadership track momentum over time."
        )
    if not trends:
        trends.append("This dataset is better suited to segmentation and performance mix analysis than to a strong time-series growth narrative.")

    distribution_notes = [
        f"{item.column} ranges from {item.min} to {item.max} with median {item.median}, indicating the likely operating range leadership should treat as normal."
        for item in profile.numeric_profiles[:3]
        if item.count > 0
    ] or ["There is not enough numeric depth here to build a strong distribution-based performance readout."]
    if_then_scenarios = []
    if profile.top_correlations:
        top_pair = profile.top_correlations[0]
        if_then_scenarios.append(
            f"If the relationship between {top_pair.pair} remains stable, then management can use movement in one metric as an early signal for the other."
        )
    if profile.quality_issues:
        if_then_scenarios.append(
            "If the highest-priority data quality issues remain unresolved, then leadership should treat detailed conclusions as directional rather than final."
        )
    if not if_then_scenarios:
        if_then_scenarios.append(
            "If the current performance pattern holds, then leadership should focus on scaling the strongest segments rather than broad-based changes."
        )

    strategy_suggestions = [
        "Concentrate executive attention on the highest-contribution metrics and segments first, then validate whether margins are holding as scale increases.",
        "Use the most decision-relevant charts to frame a clear narrative around growth quality, profitability, and concentration risk.",
    ]
    if profile.datetime_columns:
        strategy_suggestions.append(
            "Track the leading metric over time in a recurring management review so momentum changes are caught earlier."
        )

    recommendations = [
        "Prioritize decisions around the highest-confidence metrics first, and clean weak columns before using them in investor-facing narratives.",
        "Use the strongest charts to frame the story around revenue quality, profitability, and segment concentration rather than showing every available metric.",
    ]
    if profile.metadata.duplicate_rows > 0:
        recommendations.append("Resolve duplicate rows before presenting externally so growth and performance figures are not overstated.")

    return GeneratedInsightSet(
        provider="fallback",
        model="rule-based",
        warning=warning,
        sections=[
            InsightSection(title="Executive Summary", bullets=executive_summary),
            InsightSection(title="Key Opportunities", bullets=key_opportunities),
            InsightSection(title="Possible Risks", bullets=possible_risks),
            InsightSection(title="Management Actions", bullets=management_actions),
            InsightSection(title="Confidence Notes", bullets=confidence_notes),
            InsightSection(title="Data Quality", bullets=quality_findings),
            InsightSection(title="Cleaning Priorities", bullets=cleaning_priorities),
            InsightSection(title="Trends", bullets=trends),
            InsightSection(title="Correlations", bullets=strongest_correlations),
            InsightSection(title="Anomalies", bullets=anomalies),
            InsightSection(title="Distribution Notes", bullets=distribution_notes),
            InsightSection(title="If-Then Scenarios", bullets=if_then_scenarios),
            InsightSection(title="Strategy Suggestions", bullets=strategy_suggestions),
            InsightSection(title="Recommendations", bullets=recommendations),
        ],
    )


def _extract_json_object(payload: str) -> dict[str, Any]:
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        start = payload.find("{")
        end = payload.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(payload[start : end + 1])


def _request_euri_json(
    *,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int = 1400,
) -> str:
    response = requests.post(
        EURI_CHAT_COMPLETIONS_URL,
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        },
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        timeout=45,
    )
    response.raise_for_status()
    payload = response.json()
    return payload["choices"][0]["message"]["content"]


def _repair_euri_payload(
    raw_payload: str,
    *,
    api_key: str,
    model: str,
) -> str:
    repair_prompt = f"""
Return a valid JSON object only.
Repair the following malformed JSON-like content into strict JSON that matches the same schema and preserves the intended meaning.

Malformed content:
{raw_payload}
""".strip()
    return _request_euri_json(
        api_key=api_key,
        model=model,
        prompt=repair_prompt,
        max_tokens=1600,
    )


def _coerce_response_to_insights(
    payload: str,
    *,
    provider: str,
    model: str,
) -> GeneratedInsightSet:
    parsed = _extract_json_object(payload)
    sections = [
        InsightSection(
            title=title,
            bullets=[str(item) for item in parsed.get(key, []) if str(item).strip()],
        )
        for title, key in SECTION_ORDER
    ]
    return GeneratedInsightSet(provider=provider, model=model, sections=sections)


def _select_provider(
    provider: str,
    *,
    openai_api_key: str | None,
    euri_api_key: str | None,
) -> str:
    normalized = provider.strip().lower()
    if normalized in {"openai", "euri"}:
        return normalized
    if euri_api_key:
        return "euri"
    if openai_api_key:
        return "openai"
    return "fallback"


def _generate_openai_insights(
    prompt: str,
    *,
    api_key: str,
    model: str,
) -> GeneratedInsightSet:
    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            }
        ],
        text={"format": {"type": "json_object"}},
    )
    return _coerce_response_to_insights(
        response.output_text,
        provider="openai",
        model=model,
    )


def _generate_euri_insights(
    prompt: str,
    *,
    api_key: str,
    model: str,
) -> GeneratedInsightSet:
    euri_prompt = (
        "Return a valid JSON object only. "
        "Follow the requested schema exactly.\n\n"
        f"{prompt}"
    )
    message = _request_euri_json(
        api_key=api_key,
        model=model,
        prompt=euri_prompt,
        max_tokens=1400,
    )
    try:
        return _coerce_response_to_insights(
            message,
            provider="euri",
            model=model,
        )
    except Exception:
        repaired_message = _repair_euri_payload(
            message,
            api_key=api_key,
            model=model,
        )
        return _coerce_response_to_insights(
            repaired_message,
            provider="euri",
            model=model,
        )


def generate_insights(
    profile: DatasetProfile,
    *,
    provider: str,
    openai_api_key: str | None,
    openai_model: str,
    euri_api_key: str | None,
    euri_model: str,
) -> GeneratedInsightSet:
    active_provider = _select_provider(
        provider,
        openai_api_key=openai_api_key,
        euri_api_key=euri_api_key,
    )

    if active_provider == "fallback":
        return _fallback_insights(
            profile,
            warning="No supported LLM API key is configured. Showing rule-based insights.",
        )

    prompt = build_insight_prompt(profile)
    try:
        if active_provider == "euri":
            if not euri_api_key:
                return _fallback_insights(
                    profile,
                    warning="AI_PROVIDER is set to euri, but EURI_API_KEY is missing. Showing rule-based insights.",
                )
            return _generate_euri_insights(
                prompt,
                api_key=euri_api_key,
                model=euri_model,
            )

        if not openai_api_key:
            return _fallback_insights(
                profile,
                warning="AI_PROVIDER is set to openai, but OPENAI_API_KEY is missing. Showing rule-based insights.",
            )
        return _generate_openai_insights(
            prompt,
            api_key=openai_api_key,
            model=openai_model,
        )
    except Exception as exc:
        return _fallback_insights(
            profile,
            warning=f"{active_provider.capitalize()} request failed: {exc}. Showing rule-based insights instead.",
        )

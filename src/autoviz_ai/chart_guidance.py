from __future__ import annotations

import json
from dataclasses import replace

import requests
from openai import OpenAI

from autoviz_ai.insights import EURI_CHAT_COMPLETIONS_URL
from autoviz_ai.types import ChartSpec, DatasetProfile


def _heuristic_score(chart: ChartSpec) -> float:
    normalized = chart.title.lower()
    score = 0.0
    if "revenue" in normalized:
        score += 5
    if "profit" in normalized:
        score += 4.5
    if "cost" in normalized:
        score += 3.0
    if "trend" in normalized or "over time" in normalized:
        score += 4.0
    if "region" in normalized or "category" in normalized or "product" in normalized:
        score += 3.0
    if chart.chart_type in {"line", "bar", "horizontal_bar"}:
        score += 2.5
    if chart.chart_type in {"donut", "treemap", "waterfall", "area"}:
        score += 3.2
    if chart.chart_type == "bubble":
        score += 2.2
    if chart.chart_type == "scatter":
        score += 0.8
    if chart.chart_type == "heatmap":
        score += 1.5
    if chart.chart_type == "histogram":
        score -= 1.5
    if " vs " in normalized:
        score -= 0.8
    if "mix by" in normalized:
        score += 1.4
    if "share by" in normalized:
        score += 1.8
    if "bridge" in normalized:
        score += 2.2
    if "record count by" in normalized or "distribution of" in normalized:
        score -= 2.0
    if "top product by" in normalized or " by region" in normalized or " by category" in normalized:
        score += 2.0
    return score


def _is_generic_supporting_chart(chart: ChartSpec) -> bool:
    normalized = chart.title.lower()
    return normalized.startswith("record count by") or normalized.startswith("distribution of")


def _prefilter_charts(charts: list[ChartSpec], limit: int) -> list[ChartSpec]:
    high_signal = [chart for chart in charts if not _is_generic_supporting_chart(chart)]
    if len(high_signal) >= limit:
        return high_signal
    return charts


def _fallback_recommendations(charts: list[ChartSpec], limit: int) -> list[ChartSpec]:
    candidate_pool = _prefilter_charts(charts, limit)
    ranked = sorted(candidate_pool, key=lambda chart: (_heuristic_score(chart), chart.title), reverse=True)
    selected: list[ChartSpec] = []
    used_types: set[str] = set()

    for chart in ranked:
        if len(selected) >= limit:
            break
        variety_bonus = 1 if chart.chart_type not in used_types else 0
        if selected and variety_bonus == 0 and _heuristic_score(chart) < 7:
            continue
        used_types.add(chart.chart_type)
        selected.append(
            replace(
                chart,
                score=_heuristic_score(chart) + variety_bonus,
                rationale=(
                    "Selected for the executive snapshot because it explains a business outcome clearly."
                    if _heuristic_score(chart) >= 4
                    else "Selected as a supporting relationship or composition view."
                ),
            )
        )

    if len(selected) < limit:
        selected_ids = {chart.chart_id for chart in selected}
        for chart in ranked:
            if len(selected) >= limit:
                break
            if chart.chart_id in selected_ids:
                continue
            selected.append(
                replace(
                    chart,
                    score=_heuristic_score(chart),
                    rationale="Added to round out the executive snapshot with an extra supporting view.",
                )
            )
    return selected


def _candidate_prompt(profile: DatasetProfile, charts: list[ChartSpec], limit: int) -> str:
    chart_lines = []
    for chart in charts:
        chart_lines.append(
            f"- id={chart.chart_id} | title={chart.title} | type={chart.chart_type} | description={chart.description}"
        )

    return f"""
Return valid JSON only.

You are a senior data analyst preparing a leadership dashboard.
Choose the best charts for an executive snapshot that a founder, investor, or senior leader can understand quickly.
Prefer visuals that explain business performance, trend direction, composition, concentration, segment contribution, profitability, and risk.
Favor clarity and decision value over novelty.
Avoid redundant charts, noisy relationship charts, weak exploratory plots, and generic record-count views when a stronger business chart is available.
Only choose a scatter, heatmap, histogram, or treemap when it adds a clear decision-making angle.

Return JSON with this exact structure:
{{
  "recommended_ids": ["..."],
  "rationales": {{
    "chart_id": "short reason"
  }}
}}

Choose up to {limit} chart ids.
At least half of the chosen charts should be directly business-facing comparisons or trends when available.
Write rationales like a senior analyst justifying why each chart belongs in an executive review.

Dataset context:
- File: {profile.metadata.file_name}
- Rows: {profile.metadata.row_count}
- Numerical columns: {", ".join(profile.numerical_columns) or "none"}
- Categorical columns: {", ".join(profile.categorical_columns) or "none"}
- Datetime columns: {", ".join(profile.datetime_columns) or "none"}

Available charts:
{chr(10).join(chart_lines)}
""".strip()


def _rank_with_euri(profile: DatasetProfile, charts: list[ChartSpec], api_key: str, model: str, limit: int) -> list[ChartSpec]:
    candidate_pool = _prefilter_charts(charts, limit)
    prompt = _candidate_prompt(profile, candidate_pool, limit)
    response = requests.post(
        EURI_CHAT_COMPLETIONS_URL,
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 800,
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
    parsed = json.loads(payload["choices"][0]["message"]["content"])
    rationales = parsed.get("rationales", {})
    order = parsed.get("recommended_ids", [])[:limit]
    chart_map = {chart.chart_id: chart for chart in candidate_pool}
    selected: list[ChartSpec] = []
    for rank, chart_id in enumerate(order):
        chart = chart_map.get(chart_id)
        if chart is None:
            continue
        selected.append(
            replace(
                chart,
                score=float(limit - rank),
                rationale=str(rationales.get(chart_id, "Selected by Euri for dashboard usefulness.")),
            )
        )
    return selected


def _rank_with_openai(profile: DatasetProfile, charts: list[ChartSpec], api_key: str, model: str, limit: int) -> list[ChartSpec]:
    candidate_pool = _prefilter_charts(charts, limit)
    prompt = _candidate_prompt(profile, candidate_pool, limit)
    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        text={"format": {"type": "json_object"}},
    )
    parsed = json.loads(response.output_text)
    rationales = parsed.get("rationales", {})
    order = parsed.get("recommended_ids", [])[:limit]
    chart_map = {chart.chart_id: chart for chart in candidate_pool}
    selected: list[ChartSpec] = []
    for rank, chart_id in enumerate(order):
        chart = chart_map.get(chart_id)
        if chart is None:
            continue
        selected.append(
            replace(
                chart,
                score=float(limit - rank),
                rationale=str(rationales.get(chart_id, "Selected by OpenAI for dashboard usefulness.")),
            )
        )
    return selected


def recommend_charts(
    profile: DatasetProfile,
    charts: list[ChartSpec],
    *,
    provider: str,
    openai_api_key: str | None,
    openai_model: str,
    euri_api_key: str | None,
    euri_model: str,
    limit: int = 6,
) -> list[ChartSpec]:
    if not charts:
        return []

    try:
        normalized = provider.strip().lower()
        if (normalized == "euri" or (normalized == "auto" and euri_api_key)) and euri_api_key:
            selected = _rank_with_euri(profile, charts, euri_api_key, euri_model, limit)
            if selected:
                return selected
        if (normalized == "openai" or (normalized == "auto" and openai_api_key)) and openai_api_key:
            selected = _rank_with_openai(profile, charts, openai_api_key, openai_model, limit)
            if selected:
                return selected
    except Exception:
        pass

    return _fallback_recommendations(charts, limit)

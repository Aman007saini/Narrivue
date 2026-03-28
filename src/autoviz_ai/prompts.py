from __future__ import annotations

from autoviz_ai.types import DatasetProfile


def build_insight_prompt(profile: DatasetProfile) -> str:
    numeric_lines = []
    for item in profile.numeric_profiles[:8]:
        numeric_lines.append(
            (
                f"- {item.column}: count={item.count}, mean={item.mean}, median={item.median}, "
                f"min={item.min}, max={item.max}, std={item.std}, outliers={item.outlier_count}"
            )
        )

    categorical_lines = []
    for item in profile.categorical_profiles[:8]:
        top_values = ", ".join(f"{value} ({count})" for value, count in item.top_values[:5]) or "none"
        categorical_lines.append(
            f"- {item.column}: unique={item.unique_count}, top values={top_values}"
        )

    missing_lines = []
    for item in profile.missing_values[:8]:
        missing_lines.append(
            f"- {item.column}: missing={item.missing_count} ({item.missing_percentage}%)"
        )

    correlation_lines = [
        f"- {item.pair}: {item.coefficient}" for item in profile.top_correlations[:5]
    ] or ["- No strong numeric correlations were detected."]
    quality_lines = [
        f"- [{item.severity}] {item.title}: {item.description}"
        for item in profile.quality_issues[:8]
    ] or ["- No major data quality risks were detected."]
    recommendation_lines = [
        f"- {item.label}: {item.description}"
        for item in profile.cleaning_recommendations[:8]
    ] or ["- No cleaning actions are currently recommended."]
    business_lines = [
        f"- {item}" for item in profile.business_highlights[:8]
    ] or ["- No business-level highlights could be derived from the current dataset structure."]

    notes = "\n".join(f"- {note}" for note in profile.notes) or "- No additional notes."

    return f"""
You are preparing a concise investor-ready and executive-ready business briefing from this dataset.
Write like a strong strategy analyst presenting to founders, investors, or senior leadership.
Use plain English, avoid technical jargon, avoid filler, and do not mention that you are an AI model.
Focus on business implications, performance signals, operational risks, and what leadership should pay attention to next.
Act like a combined senior data analyst and business analyst.
Explicitly highlight possible risks, growth opportunities, management actions, and confidence limits when the profile supports them.

Return JSON with this exact structure:
{{
  "executive_summary": ["..."],
  "key_opportunities": ["..."],
  "possible_risks": ["..."],
  "management_actions": ["..."],
  "confidence_notes": ["..."],
  "data_quality": ["..."],
  "cleaning_priorities": ["..."],
  "trends": ["..."],
  "correlations": ["..."],
  "anomalies": ["..."],
  "distribution_notes": ["..."],
  "if_then_scenarios": ["..."],
  "strategy_suggestions": ["..."],
  "recommendations": ["..."]
}}

Dataset summary:
- File name: {profile.metadata.file_name}
- Rows: {profile.metadata.row_count}
- Columns: {profile.metadata.column_count}
- Duplicate rows: {profile.metadata.duplicate_rows}
- Memory usage (bytes): {profile.metadata.memory_usage_bytes}
- Numerical columns: {", ".join(profile.numerical_columns) or "none"}
- Categorical columns: {", ".join(profile.categorical_columns) or "none"}
- Datetime columns: {", ".join(profile.datetime_columns) or "none"}

Business highlights:
{chr(10).join(business_lines)}

Missing values:
{chr(10).join(missing_lines) or "- None"}

Numeric statistics:
{chr(10).join(numeric_lines) or "- None"}

Categorical statistics:
{chr(10).join(categorical_lines) or "- None"}

Top correlations:
{chr(10).join(correlation_lines)}

Data quality findings:
{chr(10).join(quality_lines)}

Suggested cleaning actions:
{chr(10).join(recommendation_lines)}

Notes:
{notes}

Provide 2-4 concise bullets in each section.
Only infer from the supplied summary.
Every bullet should sound presentation-ready for investors or senior management.
In executive_summary, synthesize the strongest commercial takeaways first, with a bias toward revenue quality, profitability, growth direction, and concentration risk.
In key_opportunities, highlight where the business may be able to scale, improve margins, increase focus, or double down.
In possible_risks, highlight concentration risk, margin pressure, volatility, underperformance, quality risk, or confidence gaps if they are supported by the profile.
In management_actions, recommend specific actions leadership should take next in response to the observed patterns.
In confidence_notes, explain how reliable or directional the current readout is based on data quality and dataset coverage.
Prioritize commercial performance, margin dynamics, concentration risk, momentum, anomalies, and management actions.
In cleaning_priorities, give column-specific fix priorities, why they matter to decision-making, and what confidence risk they create if ignored.
In if_then_scenarios, write practical conditional statements such as "If X continues, then Y is likely and management should do Z."
In strategy_suggestions, give concise strategic actions a data analyst would recommend to leadership based on the observed signals.
""".strip()

from __future__ import annotations

import pandas as pd
import requests

from autoviz_ai.insights import generate_insights
from autoviz_ai.profiler import build_dataset_profile
from autoviz_ai.prompts import build_insight_prompt


def test_prompt_uses_profile_summary_only() -> None:
    dataframe = pd.DataFrame({"sales": [10, 12, 14], "profit": [2, 3, 4], "region": ["N", "S", "N"]})
    profile = build_dataset_profile(dataframe, "prompt.csv")
    prompt = build_insight_prompt(profile)
    assert "Rows: 3" in prompt
    assert "sales" in prompt
    assert "region" in prompt
    assert "Business highlights" in prompt
    assert "executive_summary" in prompt
    assert "possible_risks" in prompt
    assert "key_opportunities" in prompt
    assert "management_actions" in prompt
    assert "confidence_notes" in prompt
    assert "Data quality findings" in prompt
    assert "cleaning_priorities" in prompt
    assert "if_then_scenarios" in prompt
    assert "strategy_suggestions" in prompt
    assert "investor-ready" in prompt


def test_generate_insights_falls_back_without_api_key() -> None:
    dataframe = pd.DataFrame({"sales": [10, 1000, 12], "region": ["N", "S", "N"]})
    profile = build_dataset_profile(dataframe, "fallback.csv")
    insights = generate_insights(
        profile,
        provider="auto",
        openai_api_key=None,
        openai_model="gpt-4o-mini",
        euri_api_key=None,
        euri_model="gpt-4.1-nano",
    )
    assert insights.provider == "fallback"
    assert insights.warning is not None
    assert len(insights.sections) == 14
    assert any("leadership" in bullet.lower() or "investor" in bullet.lower() for section in insights.sections for bullet in section.bullets)
    assert any("if " in bullet.lower() and " then " in bullet.lower() for section in insights.sections for bullet in section.bullets)
    assert insights.sections[0].title == "Executive Summary"
    assert any(section.title == "Possible Risks" for section in insights.sections)
    assert any(section.title == "Management Actions" for section in insights.sections)


def test_generate_insights_uses_euri_when_available(monkeypatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                            '{"trends":["Revenue is steady."],'
                            '"executive_summary":["Revenue quality appears stable with manageable volatility."],'
                            '"key_opportunities":["Margin quality supports focused scaling in the strongest segments."],'
                            '"possible_risks":["Revenue concentration should be monitored closely."],'
                            '"management_actions":["Prioritize the strongest margin segments in the next review cycle."],'
                            '"confidence_notes":["This readout is directionally strong but should be checked against missing fields."],'
                            '"correlations":["Sales and profit move together."],'
                            '"anomalies":["A small set of sales values look unusual."],'
                            '"distribution_notes":["Sales are concentrated in a narrow band."],'
                                '"if_then_scenarios":["If revenue momentum slows, then leadership should review pricing and conversion efficiency."],'
                                '"strategy_suggestions":["Focus commercial effort on the highest-margin product mix."],'
                                '"recommendations":["Review the outlier days."]}'
                            )
                        }
                    }
                ]
            }

    def fake_post(*args, **kwargs):
        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)

    dataframe = pd.DataFrame({"sales": [10, 12, 14], "profit": [1, 2, 3]})
    profile = build_dataset_profile(dataframe, "euri.csv")
    insights = generate_insights(
        profile,
        provider="auto",
        openai_api_key=None,
        openai_model="gpt-4o-mini",
        euri_api_key="test-key",
        euri_model="gpt-4.1-nano",
    )
    assert insights.provider == "euri"
    trends_section = next(section for section in insights.sections if section.title == "Trends")
    assert trends_section.bullets == ["Revenue is steady."]


def test_generate_insights_repairs_malformed_euri_json(monkeypatch) -> None:
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "content": '{"executive_summary":["Strong topline momentum],"trends":["Revenue is rising steadily."]}'
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"executive_summary":["Strong topline momentum."],'
                            '"key_opportunities":["The strongest segments appear scalable with disciplined follow-through."],'
                            '"possible_risks":["Margin stability should be monitored during expansion."],'
                            '"management_actions":["Double down on the strongest contribution segments while protecting margin quality."],'
                            '"confidence_notes":["The dataset is suitable for directional decisions."],'
                            '"trends":["Revenue is rising steadily."],'
                            '"correlations":["Revenue and profit remain linked."],'
                            '"anomalies":["No exceptional volatility is visible."],'
                            '"distribution_notes":["Core metrics stay within a controlled range."],'
                            '"if_then_scenarios":["If margin stays stable, then leadership can scale with more confidence."],'
                            '"strategy_suggestions":["Prioritize the segments driving the strongest revenue quality."],'
                            '"recommendations":["Maintain focus on profitable growth."],'
                            '"data_quality":["Data quality is sufficient for directional decisions."],'
                            '"cleaning_priorities":["No immediate cleaning priority is blocking executive review."]}'
                        )
                    }
                }
            ]
        },
    ]

    class FakeResponse:
        def __init__(self, payload: dict) -> None:
            self.payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self.payload

    def fake_post(*args, **kwargs):
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr(requests, "post", fake_post)

    dataframe = pd.DataFrame({"sales": [10, 12, 14], "profit": [1, 2, 3]})
    profile = build_dataset_profile(dataframe, "repair.csv")
    insights = generate_insights(
        profile,
        provider="auto",
        openai_api_key=None,
        openai_model="gpt-4o-mini",
        euri_api_key="test-key",
        euri_model="gpt-4.1-nano",
    )
    assert insights.provider == "euri"
    assert insights.sections[0].bullets == ["Strong topline momentum."]

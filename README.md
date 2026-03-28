# Narrivue

Narrivue is an executive analytics app that turns uploaded business datasets into a leadership-ready dashboard. It combines automated profiling, curated visualizations, data-quality guidance, and AI-generated business briefing content so a user can move from raw file upload to a structured management readout quickly.

The product is designed to feel less like a generic EDA tool and more like a virtual data analyst plus business analyst. It aims to answer:

- what is happening in the business
- where the strongest opportunities appear
- what risks may be present in the data or performance
- what leadership should do next

## What Narrivue Does

After a user uploads a `CSV` or `XLSX` file, Narrivue can:

- validate and load the dataset in session memory
- profile schema, missing values, duplicates, numeric behavior, and categorical patterns
- detect data-quality issues and recommend cleaning actions
- generate analyst-style charts chosen for business communication
- create executive-style insights using Euri or OpenAI
- fall back to rule-based insights when no LLM key is available

## Core Experience

The current dashboard is built around a few major views:

- `Executive Snapshot`
  - KPI-style summary cards
  - top visual
  - analyst-selected supporting visuals
  - board-ready narrative preview
- `Executive Briefing`
  - executive summary
  - opportunities
  - possible risks
  - management actions
  - confidence notes
  - strategy suggestions and recommendations
- `Data Quality & Cleaning`
  - detected issues
  - cleaning recommendations
  - one-click cleaning actions
  - cleaned CSV export
- `Dataset Overview`
  - column types
  - missing values
  - sample rows
  - numeric summary
  - categorical summary

## Supported Analysis Features

### File ingestion

- `CSV` and `XLSX` uploads
- 50 MB upload cap
- session-only processing
- no dataset persistence required for normal use

### Profiling

- numeric, categorical, and datetime column detection
- duplicate row counting
- missing-value summaries
- numeric statistics and outlier counts
- categorical summaries and top-value breakdowns
- business highlights derived from the dataset profile

### Visualization

Narrivue can prepare different chart families depending on the uploaded data:

- line trends
- area trends
- bar charts
- horizontal bar charts
- scatter plots
- bubble plots
- box plots
- donut charts
- treemaps
- waterfall charts
- correlation heatmaps
- histograms

The dashboard does not simply dump every available chart. It ranks and selects visuals using heuristics and optional LLM guidance so the output is closer to what a senior data analyst would present in an executive review.

### AI briefing

When an API key is configured, Narrivue generates structured business insight sections such as:

- `Executive Summary`
- `Key Opportunities`
- `Possible Risks`
- `Management Actions`
- `Confidence Notes`
- `Data Quality`
- `Cleaning Priorities`
- `Trends`
- `Correlations`
- `Anomalies`
- `Distribution Notes`
- `If-Then Scenarios`
- `Strategy Suggestions`
- `Recommendations`

## Quick Start

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -e .[dev]
```

### 3. Configure environment variables

Copy the example file:

```bash
copy .env.example .env
```

Then set your preferred provider and key.

Example with Euri:

```env
AI_PROVIDER=euri
EURI_API_KEY=your_key_here
EURI_MODEL=gpt-4.1-nano
```

Example with OpenAI:

```env
AI_PROVIDER=openai
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

You can also use automatic provider selection:

```env
AI_PROVIDER=auto
```

In `auto` mode, Narrivue prefers Euri if `EURI_API_KEY` is available, otherwise OpenAI if `OPENAI_API_KEY` is available.

### 4. Run the app

```bash
streamlit run app.py
```

Then open `http://localhost:8501`.

## Configuration

Narrivue reads configuration from `.env` and also supports `.streamlit/secrets.toml`.

Useful settings include:

- `AI_PROVIDER`
  - `auto`
  - `euri`
  - `openai`
- `EURI_API_KEY`
- `EURI_MODEL`
- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- upload-size and sample-row defaults from the app config layer

If you change `.env` or `secrets.toml` while Streamlit is already running, restart the app so the updated configuration is loaded.

## Running Without an API Key

Narrivue still works without Euri or OpenAI.

Without an API key, the app will still provide:

- dataset upload and validation
- profiling
- curated visualizations
- data quality findings
- cleaning actions
- rule-based business insights

The insight provider will show as `fallback | rule-based`.

## Docker

To run with Docker:

```bash
copy .env.example .env
docker compose up --build
```

Then open [http://localhost:8501](http://localhost:8501).

## Project Structure

```text
app.py
src/
  autoviz_ai/
    __init__.py
    chart_guidance.py
    cleaning.py
    config.py
    insights.py
    loader.py
    profiler.py
    prompts.py
    types.py
    viz.py
tests/
  test_chart_guidance.py
  test_cleaning.py
  test_insights.py
  test_loader.py
  test_profiler.py
  test_viz.py
Dockerfile
docker-compose.yml
pyproject.toml
```

## Architecture Overview

### `app.py`

The Streamlit entrypoint. It handles:

- session state
- upload flow
- layout and dashboard rendering
- analysis orchestration
- view switching

### `loader.py`

Validates uploaded files and converts them into Pandas DataFrames.

### `profiler.py`

Builds the dataset profile used by both charts and insights. This is where schema detection, statistics, quality flags, and business highlights are derived.

### `viz.py`

Builds candidate figures and chart specs. This module decides which visual types are feasible from the data.

### `chart_guidance.py`

Ranks and selects the final executive charts. It uses heuristics by default and can use an LLM provider to help choose the most relevant visuals.

### `insights.py`

Generates the structured business briefing. It supports:

- Euri
- OpenAI
- rule-based fallback

### `cleaning.py`

Applies selected cleaning actions and exports cleaned CSV output.

### `types.py`

Defines the core dataclasses shared across the app, including dataset profiles, chart specs, and insight structures.

## Testing

Run the full test suite with:

```bash
pytest
```

The tests currently cover:

- file loading and validation
- profiling behavior
- cleaning behavior
- chart generation and filtering
- chart recommendation logic
- insight prompt and fallback behavior

## Current Product Direction

Narrivue is evolving toward a stronger “virtual analyst” workflow. The current implementation already supports analyst-style chart selection and executive-style insights, but the long-term direction is broader:

- stronger risk detection
- better opportunity framing
- more adaptive chart choice by dataset type
- more professional executive presentation behavior
- richer analyst commentary under charts

## Notes

- Uploaded data is handled in session and is not intended to become a stored product dataset by default.
- Some insight quality depends on the uploaded dataset structure and the configured model.
- If the configured provider fails, the app falls back to rule-based insights rather than breaking the dashboard.

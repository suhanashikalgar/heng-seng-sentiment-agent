# Hang Seng & KOSPI Multi-Source Sentiment Research Pipeline

<p align="center">
  <strong>Exploring how social sentiment, financial news and quantitative features can be combined for next-session market research.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white" alt="pytest" />
  <img src="https://img.shields.io/badge/Charts-Plotly-3F4F75?logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Status-Research%20prototype-blue" alt="Research prototype" />
</p>

This repository contains a Python research pipeline for studying sentiment and quantitative signals for selected Hong Kong (HKEX) and South Korean (KRX) listed assets. It is organized into data ingestion, NLP/sentiment features, quantitative modelling, reporting, and tests.

> **Research disclaimer:** This is an educational software project, not investment advice, a trading recommendation, or a production-grade forecasting service. Model outputs are uncertain and must not be used to make financial decisions. Historical or synthetic demonstrations do not establish predictive performance.

## What it explores

- **Multi-source ingestion:** optional social data through Apify, financial news through Exa, and market prices through yfinance.
- **Timestamp alignment:** normalizing timestamps to UTC and aligning content to exchange trading sessions to reduce look-ahead leakage.
- **Sentiment features:** rule-based multilingual sentiment with optional transformer/LLM integrations.
- **Quantitative features:** sentiment/engagement features and technical indicators.
- **Model comparison:** walk-forward evaluation of regression models against a naive persistence baseline.
- **Reporting:** tabular outputs and interactive Plotly reports.

## Markets and example universe

The configured universe includes five illustrative tickers for each market:

| Market | Example tickers |
|---|---|
| HKEX | `0700.HK`, `9988.HK`, `0005.HK`, `3690.HK`, `1211.HK` |
| KRX | `005930.KS`, `000660.KS`, `035420.KS`, `005380.KS`, `373220.KS` |

Data source availability, exchange calendars, ticker coverage, API quotas, and provider terms can change. Confirm these before running a live collection.

## Pipeline overview

```mermaid
flowchart LR
    Social[Social sources] --> Ingest[Ingestion and UTC alignment]
    News[Financial news] --> Ingest
    Prices[Market prices] --> Ingest
    Ingest --> NLP[Sentiment and feature engineering]
    NLP --> Quant[Walk-forward model evaluation]
    Quant --> Reports[Metrics, predictions and Plotly reports]
```

## Project structure

```text
.
├── main.py
├── src/
│   ├── config.py
│   ├── ingestion/       # Social, news, market data and demo fixtures
│   ├── nlp/             # Sentiment and feature engineering
│   ├── quant/           # Models and technical indicators
│   ├── reporting/       # Report generation
│   ├── pipeline.py
│   └── schemas.py
├── tests/               # Alignment, sentiment, validation and pipeline tests
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## Setup

Python 3.10 or later is required.

### 1. Clone and create an environment

```bash
git clone https://github.com/suhanashikalgar/heng-seng-sentiment-agent.git
cd heng-seng-sentiment-agent
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional NLP and LLM dependencies are documented in `pyproject.toml`. Install only the optional integrations you intend to configure.

### 3. Configure API keys (optional for demo mode)

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env` locally and add provider credentials only if you are running the corresponding live ingestion integrations. Never commit a populated `.env` file or paste credentials into issues or logs.

## Run

The CLI exposes the following modes:

```bash
# Offline demonstration using demo fixtures
python main.py demo

# Live ingestion (requires provider credentials and network access)
python main.py run

# Verify previously generated predictions
python main.py verify --predictions reports/predictions.json
```

Run the automated tests:

```bash
pytest -v
```

Live mode depends on third-party provider availability, API quotas, network access, and current source website behavior. Use demo mode to explore the pipeline without external credentials.

## Evaluation approach

The modelling module includes expanding-window walk-forward evaluation and compares candidate regressors with a naive persistence baseline. Reported metrics may include:

- RMSE and MAE
- MAPE (where defined and numerically appropriate)
- Directional accuracy
- Spearman information coefficient
- Strategy-oriented summary statistics

**Important:** Metrics are only meaningful when generated from a documented dataset, split, target definition and reproducible run. Do not quote a performance number in a resume or report unless you can reproduce it and explain the baseline, evaluation window, leakage controls and limitations.

## Security and responsible use

- Keep API tokens in local environment variables; never commit secrets.
- Respect provider terms, robots policies, rate limits, copyright and applicable privacy requirements when collecting public content.
- Do not treat social posts as verified facts.
- Do not use the outputs as financial advice or automated trading instructions.
- Review data quality, missingness, timestamp conversion and market-calendar assumptions before interpreting results.

## Roadmap

- [ ] Publish a reproducible demo run with sample inputs and generated outputs.
- [ ] Add a concise model evaluation report with dataset provenance and baseline metrics.
- [ ] Add CI for tests and static checks.
- [ ] Add a data dictionary and feature definitions.
- [ ] Add a dashboard screenshot or short walkthrough.
- [ ] Document provider quotas, collection limitations and source attribution.

## Author

**Suhana Shikalgar** · [GitHub](https://github.com/suhanashikalgar) · [LinkedIn](https://www.linkedin.com/in/suhana-shikalgar/)

---

If you find a bug or have an improvement idea, please open an issue with reproducible steps and sanitized logs.

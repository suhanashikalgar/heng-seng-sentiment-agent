# Hang Seng (HKEX) & KOSPI (KRX) Multi-Source Sentiment Price Prediction Agent

A Python sentiment & quantitative forecasting pipeline that scrapes **2 social sources per exchange via Apify**, ingests **financial news via Exa.com**, aligns all timestamps strictly to **UTC** and trading-bar cutoffs (zero look-ahead bias), extracts creative alternative-data & technical features, trains an **out-of-sample walk-forward predictive model** for $n+1$ asset prices, and produces an interactive visual dashboard.

---

## 1. Tracked Exchanges, Assets & Data Sources

| Exchange | Tickers (5 Assets) | Apify Social Sources (2 per exchange) | News Source |
| :--- | :--- | :--- | :--- |
| **HKEX** (Hang Seng, `UTC+8`, close `16:00 HKT` / `08:00 UTC`) | `0700.HK` Tencent, `9988.HK` Alibaba, `0005.HK` HSBC, `3690.HK` Meituan, `1211.HK` BYD | 1. **LIHKG (財經台)** (`apify/playwright-scraper`)<br>2. **AAStocks & ETNet** (`apify/cheerio-scraper`) | **Exa.com** (`exa-py` `search_and_contents`) |
| **KRX** (KOSPI, `UTC+9`, close `15:30 KST` / `06:30 UTC`) | `005930.KS` Samsung, `000660.KS` SK Hynix, `035420.KS` NAVER, `005380.KS` Hyundai Motor, `373220.KS` LG Energy Solution | 1. **Naver Finance (종목토론실)** (`apify/cheerio-scraper`)<br>2. **Daum Finance (토론실)** (`apify/playwright-scraper`) | **Exa.com** (`exa-py` `search_and_contents`) |

> **Actor ID Overrides:** All 4 Apify sources default to official Apify actors (`apify/playwright-scraper`, `apify/cheerio-scraper`) that work on Apify's free tier. You can also override them in `.env` with dedicated community actors (`claude_code_reviewer/lihkg-scraper`, `bovi/aastocks-scraper`, `parseforge/naver-finance-scraper`).

---

## 2. How to Generate Your Apify & Exa API Keys

Both platforms offer free tiers sufficient to run and reproduce this pipeline:

### A. Generate `APIFY_API_TOKEN`
1. Go to [https://console.apify.com/sign-up](https://console.apify.com/sign-up) and create a free account (includes monthly free platform credits).
2. In the Apify Console left sidebar, go to **Settings → API & Integrations** (direct link: `https://console.apify.com/settings/integrations`).
3. Under **Personal API tokens**, click **+ Create new token** (or copy your default token starting with `apify_api_...`).
4. Paste it into `.env` as `APIFY_API_TOKEN=apify_api_...`.

### B. Generate `EXA_API_KEY`
1. Go to [https://dashboard.exa.ai/](https://dashboard.exa.ai/) and sign up for a free Exa developer account.
2. Open **API Keys** in the Exa Dashboard (`https://dashboard.exa.ai/api-keys`).
3. Click **Create API Key**, give it a name (e.g., `hangseng-sentiment-agent`), and copy the key.
4. Paste it into `.env` as `EXA_API_KEY=...`.

---

## 3. Setup & Usage

```bash
# 1. Create virtual environment & install dependencies
uv venv .venv
.venv\Scripts\activate      # On macOS/Linux: source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Configure API credentials
copy .env.example .env      # On macOS/Linux: cp .env.example .env
# Edit .env and fill in APIFY_API_TOKEN and EXA_API_KEY
```

### Commands
- **Run full live pipeline (Apify + Exa + yfinance):**
  ```bash
  python main.py run
  ```
- **Verify saved $n+1$ predictions against actual next-day closes & OOS metrics:**
  ```bash
  python main.py verify --predictions reports/predictions.json
  ```
- **Run offline/synthetic demo preview (no API keys required):**
  ```bash
  python main.py demo
  ```
- **Run automated unit & integration tests:**
  ```bash
  pytest -v
  ```

---

## 4. Pipeline Methodology & Creative Signals

1. **UTC & Close-Cutoff Alignment (`src/ingestion/market_data.py`):**
   - Converts heterogeneous timestamps (HKT, KST, epoch ms/s, Korean `"3분 전"`, Cantonese `"2小時前"`) into UTC.
   - Posts/articles published **after** the local exchange close (`16:00 HKT` or `15:30 KST`) or on weekends roll forward to the next trading session so day $t$ features **never leak** into day $t$'s close.
2. **Multilingual Hybrid Sentiment (`src/nlp/sentiment.py`):**
   - Domain-tuned Cantonese/Traditional Chinese, Korean stock-board slang (`떡상`, `가즈아`, `물렸다`, `爆升`, `蟹貨`, `止蝕`), and English financial lexicons with negation & crowd-reaction adjustment.
   - Optional HuggingFace `cardiffnlp/twitter-xlm-roberta-base-sentiment` (`ENABLE_TRANSFORMER_NLP=true`) and optional Gemini/OpenAI enrichment (`ENABLE_LLM_ENRICHMENT=true`).
3. **Creative Alternative-Data & Risk Features (`src/nlp/features.py`, `src/quant/technicals.py`):**
   - **Engagement- & Follower-Weighted Sentiment** ($1 + 0.5\ln(1+\text{likes}) + 0.8\ln(1+\text{reposts}) + 0.25\ln(1+\text{views}) + 0.4\ln(1+\text{followers})$).
   - **Retail vs. Institutional News Divergence** (`social_sentiment - news_sentiment`).
   - **Hype / FOMO Index** (20-day mention z-score $\times |\text{sentiment}|$).
   - **Multi-Method Support & Resistance**: Floor Pivots ($S_2, S_1, P, R_1, R_2$), 20-day Swing High/Low, Bollinger Bands, Risk/Reward ratio, and inverse-volatility fractional-Kelly position sizing.
4. **Rigorous Out-of-Sample Walk-Forward Validation (`src/quant/model.py`):**
   - Expanding-window walk-forward CV comparing `Ridge`, `ElasticNet`, `RandomForest`, and `HistGBR` against a **Naive Persistence** baseline ($\hat{P}_{t+1} = P_t$), reporting OOS RMSE, MAE, MAPE, Directional Accuracy %, Spearman IC, and OOS Strategy Sharpe.
5. **Visual Outputs (`reports/`):**
   - `reports/sentiment_report.html` — Interactive Plotly dashboard sorted by social mentions / sentiment score / direction per exchange.
   - `reports/charts/exchange_leaderboard.png` & `reports/charts/oos_predictions_grid.png`
   - `reports/ticker_summary.csv` & `reports/predictions.json`

---

## 5. Submission Checklist (`gilad@crowdwisdomtrading.com`)
- [ ] Push repository to GitHub/GitLab (ensure `.env` is **not** committed—`.gitignore` already excludes it).
- [ ] Include your `APIFY_API_TOKEN`, `EXA_API_KEY`, and the Apify Actor IDs printed in `reports/predictions.json` (`apify_actor_audit_log`).

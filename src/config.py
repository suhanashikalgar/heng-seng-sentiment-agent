"""Central configuration, asset universe, exchange metadata, and Apify Actor IDs."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AssetSpec:
    """Definition of a tracked equity asset and its search identifiers."""

    ticker: str
    exchange: str
    local_code: str
    name: str
    local_name: str
    currency: str
    cashtags: tuple[str, ...]
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class ExchangeConfig:
    """Exchange trading hours, timezone, and assigned Apify social sources."""

    code: str
    name: str
    timezone: str
    market_close_hour: int
    market_close_minute: int
    sources: tuple[str, str]


EXCHANGES: Dict[str, ExchangeConfig] = {
    "HKEX": ExchangeConfig(
        code="HKEX",
        name="Hong Kong Stock Exchange (Hang Seng)",
        timezone="Asia/Hong_Kong",
        market_close_hour=16,
        market_close_minute=0,
        sources=("lihkg", "aastocks_etnet"),
    ),
    "KRX": ExchangeConfig(
        code="KRX",
        name="Korea Exchange (KOSPI)",
        timezone="Asia/Seoul",
        market_close_hour=15,
        market_close_minute=30,
        sources=("naver_finance", "daum_finance"),
    ),
}


ASSETS: List[AssetSpec] = [
    # --- HKEX (5 Hang Seng Constituents) ---
    AssetSpec(
        ticker="0700.HK",
        exchange="HKEX",
        local_code="00700",
        name="Tencent Holdings",
        local_name="騰訊控股",
        currency="HKD",
        cashtags=("$0700", "#0700", "0700.HK", "00700"),
        keywords=("騰訊", "騰訊控股", "Tencent", "700", "0700"),
    ),
    AssetSpec(
        ticker="9988.HK",
        exchange="HKEX",
        local_code="09988",
        name="Alibaba Group",
        local_name="阿里巴巴",
        currency="HKD",
        cashtags=("$9988", "#9988", "9988.HK", "09988"),
        keywords=("阿里", "阿里巴巴", "Alibaba", "BABA", "9988"),
    ),
    AssetSpec(
        ticker="0005.HK",
        exchange="HKEX",
        local_code="00005",
        name="HSBC Holdings",
        local_name="匯豐控股",
        currency="HKD",
        cashtags=("$0005", "#0005", "0005.HK", "00005"),
        keywords=("匯豐", "匯豐控股", "大笨象", "HSBC", "0005"),
    ),
    AssetSpec(
        ticker="3690.HK",
        exchange="HKEX",
        local_code="03690",
        name="Meituan",
        local_name="美團",
        currency="HKD",
        cashtags=("$3690", "#3690", "3690.HK", "03690"),
        keywords=("美團", "Meituan", "3690"),
    ),
    AssetSpec(
        ticker="1211.HK",
        exchange="HKEX",
        local_code="01211",
        name="BYD Company",
        local_name="比亞迪股份",
        currency="HKD",
        cashtags=("$1211", "#1211", "1211.HK", "01211"),
        keywords=("比亞迪", "BYD", "1211"),
    ),
    # --- KRX (5 KOSPI Constituents) ---
    AssetSpec(
        ticker="005930.KS",
        exchange="KRX",
        local_code="005930",
        name="Samsung Electronics",
        local_name="삼성전자",
        currency="KRW",
        cashtags=("$005930", "#005930", "005930.KS", "005930"),
        keywords=("삼성전자", "삼전", "Samsung Electronics", "005930"),
    ),
    AssetSpec(
        ticker="000660.KS",
        exchange="KRX",
        local_code="000660",
        name="SK Hynix",
        local_name="SK하이닉스",
        currency="KRW",
        cashtags=("$000660", "#000660", "000660.KS", "000660"),
        keywords=("SK하이닉스", "하이닉스", "SK Hynix", "000660"),
    ),
    AssetSpec(
        ticker="035420.KS",
        exchange="KRX",
        local_code="035420",
        name="NAVER",
        local_name="네이버",
        currency="KRW",
        cashtags=("$035420", "#035420", "035420.KS", "035420"),
        keywords=("네이버", "NAVER", "035420"),
    ),
    AssetSpec(
        ticker="005380.KS",
        exchange="KRX",
        local_code="005380",
        name="Hyundai Motor",
        local_name="현대차",
        currency="KRW",
        cashtags=("$005380", "#005380", "005380.KS", "005380"),
        keywords=("현대차", "현대자동차", "Hyundai Motor", "005380"),
    ),
    AssetSpec(
        ticker="373220.KS",
        exchange="KRX",
        local_code="373220",
        name="LG Energy Solution",
        local_name="LG에너지솔루션",
        currency="KRW",
        cashtags=("$373220", "#373220", "373220.KS", "373220"),
        keywords=("LG에너지솔루션", "엔솔", "LGES", "LG Energy Solution", "373220"),
    ),
]


@dataclass
class Settings:
    """Runtime settings loaded from environment variables."""

    apify_api_token: str = field(default_factory=lambda: os.getenv("APIFY_API_TOKEN", "").strip())
    exa_api_key: str = field(default_factory=lambda: os.getenv("EXA_API_KEY", "").strip())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())

    # Apify Actor IDs (official Apify Playwright scraper by default; overridable via .env)
    apify_actors: Dict[str, str] = field(
        default_factory=lambda: {
            "lihkg": os.getenv("APIFY_LIHKG_ACTOR_ID", "apify/playwright-scraper").strip(),
            "aastocks_etnet": os.getenv("APIFY_AASTOCKS_ACTOR_ID", "apify/playwright-scraper").strip(),
            "naver_finance": os.getenv("APIFY_NAVER_ACTOR_ID", "apify/playwright-scraper").strip(),
            "daum_finance": os.getenv("APIFY_DAUM_ACTOR_ID", "apify/playwright-scraper").strip(),
        }
    )

    lookback_days: int = field(default_factory=lambda: int(os.getenv("LOOKBACK_DAYS", "10")))
    price_history_days: int = field(default_factory=lambda: int(os.getenv("PRICE_HISTORY_DAYS", "120")))
    enable_transformer_nlp: bool = field(
        default_factory=lambda: os.getenv("ENABLE_TRANSFORMER_NLP", "false").lower() == "true"
    )
    enable_llm_enrichment: bool = field(
        default_factory=lambda: os.getenv("ENABLE_LLM_ENRICHMENT", "false").lower() == "true"
    )
    output_dir: Path = field(default_factory=lambda: Path(os.getenv("REPORT_OUTPUT_DIR", "reports")))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "data")))

    def validate_live_keys(self) -> None:
        """Ensure mandatory Apify & Exa API keys are configured before live execution."""
        missing = []
        if not self.apify_api_token or "REPLACE_WITH" in self.apify_api_token:
            missing.append("APIFY_API_TOKEN (get from https://console.apify.com/settings/integrations)")
        if not self.exa_api_key or "REPLACE_WITH" in self.exa_api_key:
            missing.append("EXA_API_KEY (get from https://dashboard.exa.ai/api-keys)")
        if missing:
            raise EnvironmentError(
                "Missing mandatory live API credentials:\n  - "
                + "\n  - ".join(missing)
                + "\nCopy .env.example to .env and populate these keys, or run `python main.py demo` "
                "for an offline synthetic demonstration."
            )
